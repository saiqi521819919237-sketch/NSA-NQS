from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Iterator

import torch


class StepCostLedger:
    """Per-step wall/GPU-event timings with one synchronization at reporting."""

    def __init__(self, device: torch.device):
        self.device = device
        self._seconds: dict[str, float] = {}
        self._calls: dict[str, int] = {}
        self._pending_cuda: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            self._step_start_event = torch.cuda.Event(enable_timing=True)
            self._step_start_event.record()
            self._step_start_time = None
        else:
            self._step_start_event = None
            self._step_start_time = time.perf_counter()

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        self._calls[name] = self._calls.get(name, 0) + 1
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._pending_cuda.append((name, start, end))
        else:
            start_time = time.perf_counter()
            try:
                yield
            finally:
                self._seconds[name] = self._seconds.get(name, 0.0) + (
                    time.perf_counter() - start_time
                )

    def as_dict(self) -> dict[str, object]:
        if "training_step_total" not in self._seconds:
            if self.device.type == "cuda":
                step_end = torch.cuda.Event(enable_timing=True)
                step_end.record()
                self._pending_cuda.append(
                    ("training_step_total", self._step_start_event, step_end)
                )
                self._calls["training_step_total"] = 1
            else:
                self._seconds["training_step_total"] = (
                    time.perf_counter() - self._step_start_time
                )
                self._calls["training_step_total"] = 1
        if self._pending_cuda:
            torch.cuda.synchronize(self.device)
            for name, start, end in self._pending_cuda:
                self._seconds[name] = self._seconds.get(name, 0.0) + (
                    start.elapsed_time(end) / 1000.0
                )
            self._pending_cuda.clear()
        total = self._seconds.get("training_step_total")
        fractions = {
            name: seconds / total
            for name, seconds in self._seconds.items()
            if total is not None and total > 0 and name != "training_step_total"
        }
        peak_memory = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda" else None
        )
        return {
            "seconds": dict(sorted(self._seconds.items())),
            "calls": dict(sorted(self._calls.items())),
            "fraction_of_training_step": dict(sorted(fractions.items())),
            "peak_cuda_memory_bytes": peak_memory,
            "timing_backend": "cuda_events" if self.device.type == "cuda" else "perf_counter",
        }


@contextmanager
def measured(ledger: StepCostLedger | None, name: str) -> Iterator[None]:
    if ledger is None:
        yield
    else:
        with ledger.measure(name):
            yield
