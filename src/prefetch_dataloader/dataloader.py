from collections.abc import Iterator
from dataclasses import dataclass, field
from queue import Empty, Queue
import threading
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from ._profiling import UploadSample, timing_event
from .util import upload_list_tensor


@dataclass(slots=True, eq=False)
class _DataSlot:
    data_id: int = -1
    batch: list[torch.Tensor] = field(default_factory=list)
    uploaded_done: torch.Event | None = None
    sample: UploadSample | None = None


class _ReadyQueue(Queue):
    def observed_batches(self) -> int:
        # The terminal message, if present, is always last.
        with self.mutex:
            count = len(self.queue)
            if count and not isinstance(self.queue[-1], _DataSlot):
                count -= 1
            return count


# The timeout is only for cancellation while waiting for a free slot.
_POLL_INTERVAL = 0.05


def _upload_worker(
    iterator: Iterator,
    device: torch.device,
    stream: torch.Stream | None,
    dst_queue: Queue[_DataSlot | None | BaseException],
    slot_pool: Queue[_DataSlot],
    stop: threading.Event,
    profiling: bool,
) -> None:
    """Produce batches in order; None marks the end of the epoch."""
    data_id = 0
    if profiling:
        wait_start = perf_counter()
    try:
        while not stop.is_set():
            # Reserve capacity before pulling another CPU batch.
            try:
                slot = slot_pool.get(timeout=_POLL_INTERVAL)
            except Empty:
                continue

            if stop.is_set():
                return
            if profiling:
                sample = UploadSample(free_slot_wait_ms=(perf_counter() - wait_start) * 1000)
                load_start = perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                slot_pool.put_nowait(slot)
                dst_queue.put_nowait(None)
                return

            if profiling:
                sample.cpu_load_ms = (perf_counter() - load_start) * 1000
            if stop.is_set():
                return
            if not isinstance(batch, (list, tuple)) or any(
                not isinstance(t, torch.Tensor) or t.device.type != "cpu"
                for t in batch
            ):
                raise TypeError("Expected a flat list or tuple of CPU tensors")

            slot.data_id = data_id
            if stream is None:
                if profiling:
                    submit_start = perf_counter()
                slot.batch = upload_list_tensor(batch, device, non_blocking=False)
                if profiling:
                    sample.upload_submit_ms = (perf_counter() - submit_start) * 1000
            else:
                with stream:
                    if profiling:
                        sample.start = timing_event(stream)
                        submit_start = perf_counter()
                    slot.batch = upload_list_tensor(batch, device, non_blocking=True)
                    # A fresh event belongs to this batch, not a later slot use.
                    if profiling:
                        sample.upload_submit_ms = (perf_counter() - submit_start) * 1000
                        sample.end = slot.uploaded_done = timing_event(stream)
                    else:
                        slot.uploaded_done = stream.record_event()
            if profiling:
                slot.sample = sample
            del batch
            dst_queue.put_nowait(slot)
            data_id += 1
            if profiling:
                wait_start = perf_counter()
    except BaseException as exc:
        # One extra queue position is reserved for the terminal message.
        if not stop.is_set():
            dst_queue.put_nowait(exc)


class DevicePrefetchDataLoader:
    """Single-consumer wrapper for DataLoader batches of CPU tensors.

    CUDA (including ROCm) and XPU use a dedicated transfer stream. Other
    devices use blocking transfers on the uploader thread. Returned batches
    are lists of tensors and can be retained across iterations.
    """

    def __init__(self, dataloader: DataLoader, prefetch_size: int, device: torch.device | str):
        if not isinstance(prefetch_size, int) or prefetch_size <= 0:
            raise ValueError("prefetch_size must be a positive integer")
        self._loader = dataloader
        self._prefetch_size = prefetch_size
        self._device = torch.device(device)
        self._stream: torch.Stream | None = None
        self._uploader: threading.Thread | None = None
        self._iterator: Iterator | None = None
        self._stop = threading.Event()
        self._finished = True
        self._slots = _ReadyQueue(prefetch_size + 1)
        # Optional, epoch-local diagnostic sink. Public batches contain tensors only.
        self._profile: dict[int, UploadSample] | None = None
        self._slots_pool: Queue[_DataSlot] = Queue(prefetch_size)

    def __len__(self) -> int:
        return len(self._loader)

    def reset(self) -> None:
        """Discard an unfinished epoch, if any, and start a new one."""
        self.close()
        # Start DataLoader processes in the calling thread, not the uploader.
        iterator = iter(self._loader)
        if self._stream is None and self._device.type in ("cuda", "xpu"):
            self._stream = torch.Stream(device=self._device)
            self._device = self._stream.device

        self._iterator = iterator
        self._slots = _ReadyQueue(self._prefetch_size + 1)
        if self._profile is not None:
            self._profile.clear()
        self._slots_pool = Queue(self._prefetch_size)
        for _ in range(self._prefetch_size):
            self._slots_pool.put_nowait(_DataSlot())
        self._stop = threading.Event()
        self._uploader = threading.Thread(
            target=_upload_worker,
            args=(iterator, self._device, self._stream, self._slots,
                  self._slots_pool, self._stop, self._profile is not None),
            name="DevicePrefetchDataLoader-uploader",
            daemon=True,
        )
        try:
            self._uploader.start()
        except BaseException:
            self._uploader = None
            self.close()
            raise
        self._finished = False

    def __iter__(self):
        # Preserve an explicitly reset/active epoch; restart after exhaustion.
        if self._finished:
            self.reset()
        return self

    def __next__(self) -> list[torch.Tensor]:
        if self._finished:
            raise StopIteration

        try:
            if self._profile is not None:
                queue_size = self._slots.observed_batches()
                request = perf_counter()
            slot = self._slots.get()
            if self._profile is not None:
                ready_wait_ms = (perf_counter() - request) * 1000
            if slot is None:
                self.close()
                raise StopIteration
            if isinstance(slot, BaseException):
                self.close()
                raise RuntimeError("Device prefetch worker failed") from slot

            batch = slot.batch
            if slot.sample is not None:
                slot.sample.ready_queue_size = queue_size
                slot.sample.ready_slot_wait_ms = ready_wait_ms
                self._profile[slot.data_id] = slot.sample
                slot.sample = None
            if slot.uploaded_done is not None:
                compute_stream = torch.accelerator.current_stream(self._device)
                compute_stream.wait_event(slot.uploaded_done)
                for tensor in batch:
                    tensor.record_stream(compute_stream)

            # Only the container is recycled. Never mutate the returned list.
            slot.batch = []
            slot.uploaded_done = None
            self._slots_pool.put_nowait(slot)
            return batch
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop prefetching and release queued batches (also after break)."""
        self._stop.set()
        if self._uploader is not None:
            # A blocked DataLoader next() must return before join can finish.
            self._uploader.join()
        self._uploader = None
        self._iterator = None
        self._finished = True
        # Drop queued references only after the producer has stopped.
        self._slots = _ReadyQueue(self._prefetch_size + 1)
        self._slots_pool = Queue(self._prefetch_size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
