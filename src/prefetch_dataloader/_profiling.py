"""Private timing records shared with the diagnostic benchmark."""
from dataclasses import dataclass

import torch


def timing_event(stream):
    event = torch.Event(device=stream.device, enable_timing=True)
    event.record(stream)
    return event


@dataclass(slots=True)
class UploadSample:
    cpu_load_ms: float | None = None
    free_slot_wait_ms: float | None = None
    ready_slot_wait_ms: float | None = None
    ready_queue_size: int | None = None
    upload_submit_ms: float | None = None
    start: torch.Event | None = None
    end: torch.Event | None = None

    def metrics(self):
        # Called only after all measured copies and their dependent work finish.
        values = {key: getattr(self, key) for key in (
            "cpu_load_ms", "free_slot_wait_ms", "ready_slot_wait_ms",
            "ready_queue_size", "upload_submit_ms",
        ) if getattr(self, key) is not None}
        if self.ready_queue_size is not None:
            values["queue_empty_rate"] = int(self.ready_queue_size == 0)
        if self.start is not None:
            values["upload_gpu_ms"] = self.start.elapsed_time(self.end)
        return values
