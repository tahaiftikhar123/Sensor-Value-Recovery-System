"""Dataset-scoped recovery results shared by the monitoring views."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data_processing.missing_values import RECOVERED, Recovery, reconstruct
from data_processing.validation import ValidatedData


@dataclass
class Workspace:
    key: tuple
    original: pd.DataFrame
    data: ValidatedData
    sensor: str
    mode: str = "Linear"
    results: dict[str, dict[str, Recovery]] = field(default_factory=dict)
    batches: set[str] = field(default_factory=set)
    activity: deque = field(default_factory=lambda: deque(maxlen=20))

    def log(self, message: str, sensor: str | None = None) -> None:
        self.activity.appendleft((datetime.now(timezone.utc), message, sensor))

    def apply(self, method: str, sensors: tuple[str, ...], *, batch: bool = False) -> None:
        results = self.results.setdefault(method, {})
        for sensor in sensors:
            if sensor not in results:
                results[sensor] = reconstruct(self.data.hours, self.data.readings[sensor].to_numpy(), method)
        count = sum(int((results[sensor].status == RECOVERED).sum()) for sensor in sensors)
        if batch:
            self.batches.add(method)
            self.log(f"{method} reconstructed {count:,} readings across {len(sensors)} sensors.")
        else:
            self.log(f"{method} reconstructed {count:,} readings.", sensors[0])

    def recovered_mask(self, method: str) -> pd.DataFrame:
        mask = pd.DataFrame(False, index=self.data.readings.index, columns=self.data.readings.columns)
        for sensor, result in self.results.get(method, {}).items():
            mask[sensor] = result.status == RECOVERED
        return mask


def status_counts(recorded: np.ndarray, reconstructed: np.ndarray) -> tuple[int, int, int, float]:
    missing = ~recorded
    total_missing = int(missing.sum())
    recovered = int((missing & reconstructed).sum())
    remaining = total_missing - recovered
    completeness = 100 * (recorded.size - remaining) / recorded.size if recorded.size else 0.0
    return total_missing, recovered, remaining, completeness
