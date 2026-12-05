"""Compact sensor cards and analysis shortcuts."""

from html import escape

import numpy as np
import streamlit as st

from data_processing.missing_values import sensor_label
from data_processing.workspace import Workspace, status_counts


def sensor_card(sensor: str, value: float, subtitle: str, status: str, summary: str, trend=(), *, titled=True) -> None:
    values = np.asarray(trend, dtype=float)
    finite = np.isfinite(values)
    bars = ""
    if finite.any():
        magnitude = np.max(np.abs(values[finite]))
        scaled = values / (magnitude if magnitude else 1)
        low, high = np.min(scaled[finite]), np.max(scaled[finite])
        heights = 25 + 75 * (scaled - low) / (high - low) if high > low else np.full(len(values), 55)
        bars = '<div class="sensor-trend" aria-hidden="true">' + "".join(
            f'<i style="height:{height:.1f}%"></i>' if valid else '<i class="gap"></i>'
            for valid, height in zip(finite, heights)
        ) + "</div>"
    tone = {"Missing Data": "missing", "Missing": "missing", "Pending": "pending",
            "Partially Recovered": "pending", "Recovered": "recovered"}.get(status, "recorded")
    current = f"{value:.7g}" if np.isfinite(value) else "—"
    heading = f'<div class="sensor-card-title">{escape(sensor_label(sensor))}</div>' if titled else ""
    st.html(
        f'<div class="sensor-card">{heading}'
        f'<div class="sensor-card-title"><strong>{current}</strong>'
        f'<span class="sensor-dot {tone}" aria-hidden="true"></span></div>'
        f'<div class="sensor-muted">{escape(subtitle)}</div>'
        f'{bars}<div class="sensor-card-status {tone}">{escape(status)}</div>'
        f'<div class="sensor-muted">{escape(summary)}</div></div>'
    )


def sensor_status(original_missing: int, recovered: int) -> str:
    if not original_missing:
        return "Available"
    if recovered == original_missing:
        return "Recovered"
    return "Partially Recovered" if recovered else "Missing Data"


def show_control_room(workspace: Workspace, go) -> None:
    st.title("Industrial Control Room")
    st.caption("Dataset availability and recovery across the active sensor channels.")
    data = workspace.data
    method = "Linear" if workspace.mode == "Compare both methods" else workspace.mode
    recovered_mask = workspace.recovered_mask(method)
    missing, recovered, remaining, completeness = status_counts(
        data.readings.notna().to_numpy(), recovered_mask.to_numpy(),
    )
    original = 100 * (1 - missing / data.readings.size)
    with st.container(key="dataset_stats"):
        metrics = st.columns(6, gap="small")
        for column, (label, value) in zip(metrics, (
            ("Sensors", data.readings.shape[1]), ("Records", f"{len(data.readings):,}"),
            ("Original missing", f"{missing:,}"), ("Recovered", f"{recovered:,}"),
            ("Remaining", f"{remaining:,}"), ("Completeness", f"{completeness:.1f}%"),
        )):
            column.metric(label, value)
    st.caption(f"Original completeness {original:.1f}% · Showing {method} recovery results")
    actions = st.columns(4)
    actions[0].button("Load Dataset", on_click=go, args=("Dataset Recovery",))
    actions[1].button("Recover All Sensors", on_click=workspace.apply,
                      args=(method, tuple(data.readings.columns)), kwargs={"batch": True}, disabled=method in workspace.batches)
    actions[2].button("Start Live Simulation", on_click=go, args=("Live Simulator",), kwargs={"start": True})
    actions[3].button("Open Recovery Heatmap", on_click=go, args=("Recovery Heatmap",))

    st.subheader("Sensor monitoring")
    sensors = data.readings.columns.tolist()
    with st.container(key="sensor_grid"):
        for start in range(0, len(sensors), 5):
            for index, (column, sensor) in enumerate(zip(st.columns(5, gap="small"), sensors[start:start + 5]), start):
                readings = data.readings[sensor]
                available = readings.dropna()
                gap_count = int(readings.isna().sum())
                filled = int(recovered_mask[sensor].sum())
                availability = 100 * (len(available) + filled) / len(readings)
                time = data.timestamps.loc[available.index[-1]].strftime("%b %d · %H:%M UTC") if len(available) else "No recorded reading"
                with column, st.container(border=True, gap="xxsmall", key=f"sensor_tile_{index}"):
                    st.button(sensor_label(sensor), key=f"open_{sensor}", width="stretch",
                              on_click=go, args=("Dataset Recovery", sensor), help=f"Open {sensor_label(sensor)} analysis")
                    sensor_card(sensor, available.iloc[-1] if len(available) else np.nan, time, sensor_status(gap_count, filled),
                                f"{gap_count} gaps · {filled} recovered · {availability:.1f}% ready",
                                readings.tail(24).to_numpy(), titled=False)
    st.subheader("Recent activity")
    with st.container(height=150, border=True):
        for time, message, sensor in workspace.activity:
            st.caption(f"{time:%H:%M:%S} UTC · {sensor_label(sensor) + ' · ' if sensor else ''}{message}")
