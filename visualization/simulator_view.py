"""Session controls and bounded live plots for dataset replay."""

from time import monotonic

import numpy as np
import pandas as pd
import streamlit as st

from data_processing.missing_values import METHODS, RECORDED, RECOVERED, Recovery, sensor_label
from data_processing.simulator import Simulation
from visualization.dashboard import show_table
from visualization.graphs import sensor_figure
from visualization.monitoring import sensor_card

SPEEDS = {"Slow · 0.5 rows/s": 2.0, "Normal · 1 row/s": 1.0, "Fast · 4 rows/s": 0.25}


def show_simulator(sim: Simulation) -> None:
    st.title("Live Sensor Failure Simulator")
    st.caption("Replay the active dataset and simulate collection interruptions. Times below come from the dataset.")
    controls = st.columns([1, 1, 1, 1.5, 1.3, 1.15], gap="small", vertical_alignment="bottom")
    action = "Resume" if sim.position else "Start"
    if controls[0].button(action, disabled=sim.running or sim.position == sim.total, width="stretch"):
        sim.running = True
        sim.next_tick = monotonic()
        st.rerun()
    if controls[1].button("Pause", disabled=not sim.running, width="stretch"):
        sim.running = False
        st.rerun()
    if controls[2].button("Reset", width="stretch"):
        st.session_state.simulation = Simulation(sim.data)
        st.rerun()

    speed = controls[3].selectbox("Playback speed", list(SPEEDS), index=1)
    method = controls[4].selectbox("Recovery method", METHODS)
    automatic = controls[5].toggle("Auto recovery", value=True)
    interval = SPEEDS[speed]
    actions = st.columns([1, 1, 2], gap="small", vertical_alignment="bottom")
    if actions[0].button("Step Forward", disabled=sim.running or sim.position == sim.total):
        sim.advance(method, automatic)
    if actions[1].button("Recover Pending", disabled=not (sim.running or sim.pending)):
        sim.recover(method)
    sensors = sim.data.readings.columns.tolist()
    chart_sensor = actions[2].selectbox("Chart sensor", sensors, format_func=sensor_label)
    with st.expander("Simulate a sensor failure", expanded=True):
        sensor_col, type_col, length_col, probability_col, trigger_col = st.columns(
            [2, 2, 1, 1, 1.5], gap="small", vertical_alignment="bottom",
        )
        sensor = sensor_col.selectbox("Affected sensor", sensors, format_func=sensor_label)
        failure = type_col.selectbox("Failure type", ["Single reading", "Consecutive readings", "Random missing readings"])
        length = length_col.number_input("Steps", min_value=1, max_value=10, value=3, disabled=failure == "Single reading")
        probability = probability_col.number_input("Chance (%)", 0, 100, 50, disabled=failure != "Random missing readings")
        if trigger_col.button("Trigger Failure", disabled=sim.position == sim.total):
            count = sim.schedule(sensor, 1 if failure == "Single reading" else length,
                                 probability / 100 if failure == "Random missing readings" else 1)
            st.caption(f"{count} upcoming replay gaps scheduled.")

    @st.fragment(run_every=interval if sim.running else None)
    def replay() -> None:
        if sim.tick(monotonic(), interval, method, automatic) and not sim.running:
            st.rerun()
        show_replay(sim, chart_sensor)

    replay()


def show_replay(sim: Simulation, sensor: str) -> None:
    position = sim.position
    state = "Complete" if position == sim.total else "Playing" if sim.running else "Paused" if position else "Ready"
    stamp = sim.data.timestamps.iloc[position - 1].strftime("%b %d · %H:%M UTC") if position else "Awaiting first row"
    st.progress(position / sim.total, text=f"{state} · {position:,} / {sim.total:,} rows · {stamp}")
    if not position:
        return
    current = sim.visible[position - 1]
    sensors = sim.data.readings.columns
    pending = np.bincount([column for _, column in sim.pending], minlength=len(sensors))
    counts = np.bincount([column for _, column in sim.estimates], minlength=len(sensors))
    with st.container(key="sim_sensor_grid"):
        for start in range(0, len(sensors), 5):
            for i, col in enumerate(st.columns(5, gap="small")[:len(sensors[start:start + 5])], start):
                past = sim.visible[:position - 1, i]
                known = past[np.isfinite(past)]
                previous = f"Previous {known[-1]:.7g}" if len(known) else "No previous reading"
                estimate = sim.estimates.get((position - 1, i))
                status = "Recorded" if np.isfinite(current[i]) else "Recovered" if estimate else "Pending"
                with col, st.container(border=True, gap="xxsmall", key=f"replay_tile_{i}"):
                    sensor_card(sensors[i], estimate.value if estimate else current[i], previous, status,
                                f"{pending[i]} pending · {counts[i]} recovered")
    chart, activity = st.columns([2.2, 1], gap="small")
    with chart, st.container(border=True):
        i = sensors.get_loc(sensor)
        left = max(0, position - 40)
        originals = sim.visible[left:position, i]
        flags = np.full(len(originals), RECORDED, dtype=object)
        methods = {}
        for row in range(left, position):
            estimate = sim.estimates.get((row, i))
            if estimate:
                if estimate.method not in methods:
                    methods[estimate.method] = Recovery(originals.copy(), flags.copy())
                methods[estimate.method].values[row - left] = estimate.value
                methods[estimate.method].status[row - left] = RECOVERED
        st.pyplot(sensor_figure(sim.data.timestamps.iloc[left:position], originals, sensor_label(sensor),
                                methods or None, show_all_gaps=True))
        verified = [
            {"Time (UTC)": sim.data.timestamps.iloc[row], "Actual": original, "Estimate": sim.estimates[row, i].value,
             "Absolute error": abs(original - sim.estimates[row, i].value), "Method": sim.estimates[row, i].method}
            for (row, col), original in sim.hidden.items() if col == i and (row, i) in sim.estimates
        ]
        if verified:
            with st.expander("Accuracy on intentionally hidden readings"):
                show_table(pd.DataFrame(verified))
    with activity, st.container(height=312, border=True):
        st.subheader("Recovery events")
        for row, message in list(sim.events)[:35]:
            when = sim.data.timestamps.iloc[row].strftime("%b %d %H:%M UTC") if row is not None else "Playback control"
            st.caption(f"{when} · {message}")
