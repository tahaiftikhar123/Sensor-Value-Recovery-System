"""Availability matrix and inspection for dataset and replay observations."""

import numpy as np
import pandas as pd
import streamlit as st

from data_processing.missing_values import METHODS, estimate_at, sensor_label
from data_processing.workspace import status_counts
from visualization.laboratory import calculation_details

COLORS = {"Recorded": "#3E957B", "Missing": "#CA624F", "Reconstructed": "#3D83AC", "Pending": "#D59841"}


def heatmap_cells(recorded, reconstructed, sensor_indices, start, stop, *, after, replay):
    """Keep identical coordinates for the original and recovered views."""
    rows = []
    for column in sensor_indices:
        for position in range(start, stop):
            status = "Recorded" if recorded[position, column] else (
                "Reconstructed" if after and reconstructed[position, column] else
                "Pending" if replay and after else "Missing"
            )
            rows.append((column, position, status))
    return rows


def show_heatmap(workspace, simulation) -> None:
    st.title("Sensor Recovery Heatmap")
    st.caption("Inspect the original gaps and reconstructed readings at the same timestamps.")
    data = workspace.data
    controls = st.columns([1, 1, 1, 1, .85, 1], gap="small")
    source = controls[0].selectbox("Source", ("Active dataset", "Live replay"))
    replay = source == "Live replay"
    after = controls[1].radio("View", ("Original Dataset", "After Recovery")) == "After Recovery"
    sensors = data.readings.columns.tolist()
    sensor = controls[2].selectbox("Sensor filter", [None, *sensors], key="heat_sensor",
                                  format_func=lambda name: sensor_label(name) if name is not None else "All sensors")
    default_method = workspace.mode if workspace.mode in METHODS else METHODS[0]
    method = controls[3].selectbox("Dataset method", METHODS, index=METHODS.index(default_method), disabled=replay)
    size = controls[4].selectbox("Window size", (25, 50, 100, 200))
    if replay and not simulation.position:
        st.info("Start or step through Live Simulator to inspect replayed rows.")
        return
    if replay:
        values = simulation.visible[:simulation.position]
        recovered = np.zeros_like(values, dtype=bool)
        for position, column in simulation.estimates:
            recovered[position, column] = True
    else:
        values = data.readings.to_numpy()
        if after:
            selected = (sensor,) if sensor is not None else tuple(sensors)
            available = workspace.results.get(method, {})
            if any(name not in available for name in selected):
                with st.spinner(f"Reconstructing missing readings with {method}…"):
                    workspace.apply(method, selected, batch=sensor is None)
        recovered = workspace.recovered_mask(method).to_numpy()

    start = controls[5].number_input("Start row", 1, len(values), 1, key=f"heat_start_{workspace.key}_{source}") - 1
    stop = min(start + size, len(values))
    indices = [sensors.index(sensor)] if sensor is not None else list(range(len(sensors)))
    recorded = np.isfinite(values)
    scoped = np.ix_(range(start, stop), indices)
    window_recorded = recorded[scoped]
    window_recovered = recovered[scoped] if after else np.zeros_like(window_recorded)
    missing, filled, remaining, _ = status_counts(window_recorded, window_recovered)
    metrics = st.columns(5, gap="small")
    for column, (label, value) in zip(metrics, (
        ("Recorded", int(window_recorded.sum())), ("Original missing", missing),
        ("Reconstructed", filled), ("Remaining", remaining),
        ("Window recovery", f"{100 * filled / missing:.1f}%" if missing else "—"),
    )):
        column.metric(label, value)
    st.caption(f"Rows {start + 1}–{stop} of {len(values):,} · {data.timestamps.iloc[start]:%b %d %H:%M} to {data.timestamps.iloc[stop - 1]:%b %d %H:%M} UTC"
               + (" · Estimates retain their recovery-time method." if replay else ""))
    if after and not missing:
        st.caption("There are no missing readings in this window.")
    elif after and not filled:
        st.caption(
            "No readings in this window have been recovered during replay yet." if replay else
            f"{method} could not reconstruct any gaps in this window."
        )

    cells = pd.DataFrame(heatmap_cells(recorded, recovered, indices, start, stop, after=after, replay=replay),
                         columns=["column", "position", "Status"])
    cells["Sensor"] = [sensor_label(sensors[i]) for i in cells["column"]]
    cells["Row"] = cells["position"] + 1
    cells["Timestamp"] = [data.timestamps.iloc[i].strftime("%Y-%m-%d %H:%M:%S UTC") for i in cells["position"]]
    spec = {
        "height": max(28, 22 * len(indices)),
        "autosize": {"type": "fit-x", "contains": "padding"},
        "mark": {"type": "rect", "cornerRadius": 2, "stroke": "#F1F5F4", "strokeWidth": 0.7, "cursor": "pointer"},
        "params": [{"name": "cell", "select": {"type": "point", "fields": ["column", "position"], "toggle": False}}],
        "encoding": {
            "x": {
                "field": "Row", "type": "ordinal",
                "axis": {"title": "Chronological row", "labelAngle": 0, "labelOverlap": True, "labelFontSize": 13},
            },
            "y": {
                "field": "Sensor", "type": "ordinal", "sort": [sensor_label(sensors[i]) for i in indices],
                "axis": {"title": None, "labelFontSize": 14, "labelLimit": 180},
            },
            "color": {"field": "Status", "type": "nominal", "scale": {"domain": list(COLORS), "range": list(COLORS.values())},
                      "legend": {"orient": "bottom", "title": None}},
            "tooltip": [{"field": name, "type": "nominal"} for name in ("Sensor", "Timestamp", "Status")],
        },
    }
    chart = st.vega_lite_chart(cells, spec, width="stretch", key=f"heat_{workspace.key}_{source}_{start}_{stop}_{sensor}_{after}_{method}",
                               on_select="rerun", selection_mode="cell", alt="Sensor availability by chronological row.")
    chosen = chart.selection.get("cell", [])
    default_col = chosen[0]["column"] if chosen and chosen[0]["column"] in indices else indices[0]
    default_row = chosen[0]["position"] + 1 if chosen and start <= chosen[0]["position"] < stop else start + 1
    left, right = st.columns(2)
    column = left.selectbox("Inspect sensor", indices, index=indices.index(default_col),
                            format_func=lambda i: sensor_label(sensors[i]), key=f"inspect_sensor_{source}_{sensor}_{default_row}_{default_col}")
    row = right.number_input("Inspect chronological row", start + 1, stop, default_row,
                             key=f"inspect_row_{source}_{start}_{stop}_{default_row}_{default_col}") - 1
    status = heatmap_cells(recorded, recovered, [column], row, row + 1, after=after, replay=replay)[0][2]
    st.subheader(f"{sensor_label(sensors[column])} · row {row + 1}")
    original = f"{values[row, column]:.8g}" if recorded[row, column] else "Missing"
    st.write(f"{data.timestamps.iloc[row]} · Original {original} · **{status}**")
    if status == "Reconstructed":
        estimate = simulation.estimates[row, column] if replay else estimate_at(
            data.hours, values[:, column], data.hours[row], method,
        )
        st.write(f"{estimate.method} estimate · **{estimate.value:.8g}**")
        calculation_details(estimate, data.hours, values[:, column], data.timestamps)
