"""Batch sources and transfer strategies used by the stage benchmarks."""
import time

import torch

from prefetch_dataloader._profiling import UploadSample, timing_event
from prefetch_dataloader.util import upload_list_tensor


class BatchBank:
    """Finite iterator over immutable, already collated batches."""

    def __init__(self, dataset, batch_size, device, steps, pinned):
        self.steps = steps
        self.batches = []
        for offset in range(0, dataset.cycle_images, batch_size):
            indices = torch.arange(offset, offset + batch_size) % len(dataset.labels)
            batch = [dataset.images[indices], dataset.labels[indices]]
            if pinned:
                batch = [tensor.pin_memory() for tensor in batch]
            elif device.type != "cpu":
                batch = upload_list_tensor(batch, device, non_blocking=False)
            self.batches.append(batch)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for index in range(self.steps):
            yield self.batches[index % len(self.batches)]


def transfer(batch, device, non_blocking, stream, sample, buffers=None):
    if sample is not None:
        if stream is not None:
            sample.start = timing_event(stream)
        start = time.perf_counter()
    if buffers is None:
        result = upload_list_tensor(batch, device, non_blocking)
    else:
        # Stage B only. All writes are ordered on one stream, without consumers.
        for dst, src in zip(buffers, batch):
            dst.copy_(src, non_blocking=non_blocking)
        result = buffers
    if sample is not None:
        sample.upload_submit_ms = (time.perf_counter() - start) * 1000
        if stream is not None:
            sample.end = timing_event(stream)
    return result


def on_demand(source, device, compute, profile):
    """Acquire i on the compute stream, then submit i+1 before yielding i."""
    iterator = iter(source)
    stream = torch.Stream(device=device) if compute is not None else None

    def preload(index):
        sample = UploadSample() if profile is not None else None
        if sample is not None:
            start = time.perf_counter()
        batch = next(iterator)
        if sample is not None:
            sample.cpu_load_ms = (time.perf_counter() - start) * 1000
            profile[index] = sample
        if stream is None:
            return transfer(batch, device, False, None, sample), None
        with stream:
            result = transfer(batch, device, True, stream, sample)
            done = sample.end if sample is not None else stream.record_event()
        return result, done

    count = len(source)
    if count:
        batch, done = preload(0)
    for index in range(count):
        if compute is not None:
            compute.wait_event(done)
            for tensor in batch:
                tensor.record_stream(compute)
        current = batch
        if index + 1 < count:
            batch, done = preload(index + 1)
        yield current
