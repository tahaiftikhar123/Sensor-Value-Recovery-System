"""Replay timestamped observations one row at a time."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from data_processing.missing_values import RECOVERED, Estimate, estimate_at, sensor_label
from data_processing.validation import ValidatedData


@dataclass
class Simulation:
    data: ValidatedData
    seed: int = 42
    position: int = 0
    running: bool = False
    next_tick: float = 0.0
    planned: set[tuple[int, int]] = field(default_factory=set)
    pending: set[tuple[int, int]] = field(default_factory=set)
    hidden: dict[tuple[int, int], float] = field(default_factory=dict)
    estimates: dict[tuple[int, int], Estimate] = field(default_factory=dict)
    events: deque = field(default_factory=lambda: deque(maxlen=100))

    def __post_init__(self) -> None:
        self.visible = np.full(self.data.readings.shape, np.nan)
        self.rng = np.random.default_rng(self.seed)

    @property
    def total(self) -> int:
        return len(self.data.readings)

    def schedule(self, sensor: str, length: int, probability: float = 1.0) -> int:
        column = self.data.readings.columns.get_loc(sensor)
        rows = range(self.position, min(self.position + length, self.total))
        planned = {(row, column) for row in rows if self.rng.random() < probability} - self.planned
        self.planned.update(planned)
        self.events.appendleft((None, f"{sensor_label(sensor)} · {len(planned)} new replay gaps scheduled."))
        return len(planned)

    def advance(self, method: str, automatic: bool) -> bool:
        if self.position >= self.total:
            self.running = False
            return False
        row = self.position
        readings = self.data.readings.iloc[row].to_numpy(dtype=float, copy=True)
        for column in range(len(readings)):
            cell = (row, column)
            if cell in self.planned:
                self.planned.remove(cell)
                if np.isfinite(readings[column]):
                    self.hidden[cell] = float(readings[column])
                    readings[column] = np.nan
        self.visible[row] = readings
        self.position += 1
        names = self.data.readings.columns
        present = int(np.isfinite(readings).sum())
        self.events.appendleft((row, f"{present} recorded readings received."))
        for column in np.flatnonzero(~np.isfinite(readings)):
            cell = (row, int(column))
            self.pending.add(cell)
            source = "Simulated interruption" if cell in self.hidden else "Source gap"
            self.events.appendleft((row, f"{sensor_label(names[column])} pending · {source}."))
        if automatic:
            self.recover(method)
        if self.position == self.total:
            self.running = False
        return True

    def recover(self, method: str) -> int:
        """Fill eligible gaps using only the received, unmasked originals."""
        if not self.pending:
            return 0
        hours = self.data.hours[:self.position]
        recorded = {}
        filled = []
        for row, column in sorted(self.pending):
            if column not in recorded:
                values = self.visible[:self.position, column]
                known = np.flatnonzero(np.isfinite(values))
                recorded[column] = values, known, hours[known]
            values, known, known_hours = recorded[column]
            if len(known) < 2 or not known[0] < row < known[-1]:
                continue
            estimate = estimate_at(hours, values, hours[row], method, known=known, known_times=known_hours)
            if estimate.status == RECOVERED:
                cell = (row, column)
                self.estimates[cell] = estimate
                filled.append(cell)
                label = sensor_label(self.data.readings.columns[column])
                self.events.appendleft((
                    self.position - 1, f"{label} reconstructed at {self.data.timestamps.iloc[row]:%b %d %H:%M}"
                    f" · {estimate.value:.6g} ({method}).",
                ))
        self.pending.difference_update(filled)
        return len(filled)

    def tick(self, now: float, interval: float, method: str, automatic: bool) -> bool:
        if not self.running or now < self.next_tick:
            return False
        self.next_tick = now + interval
        return self.advance(method, automatic)
