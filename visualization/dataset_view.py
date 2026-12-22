"""Dataset recovery panels."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data_processing.missing_values import (
    DEFAULT_COMPARISON, INVALID, METHODS, RECOVERED, missing_summary, recover_all, sensor_label, sensor_results,
)
from data_processing.validation import normalized
from evaluation.accuracy import evaluate
from visualization.dashboard import download_csv, show_table
from visualization.graphs import sensor_figure
from numerical_methods.newton_interpolation import NEWTON_METHODS
from visualization.laboratory import COMPARE, comparison_methods


def show_evaluation(hours, readings, timestamps, selected_methods) -> None:
    method_col, holdout_col, seed_col = st.columns([2, 1, 1])
    methods = method_col.multiselect(
        "Methods to evaluate", METHODS, default=selected_methods, key=f"accuracy_methods_{selected_methods}",
    )
    holdout = holdout_col.number_input("Holdout (%)", 1, 90, 10, help="Share of eligible recorded readings to hide.")
    seed = seed_col.number_input("Random seed", 0, 2**32 - 1, 42, help="Change this to choose a different holdout sample.")
    if not methods:
        st.info("Select at least one method to evaluate.")
        return
    evaluation = evaluate(hours, readings, seed, methods=tuple(methods), holdout_percent=holdout)
    if not evaluation.held_out:
        st.info("Accuracy evaluation needs at least three recorded readings.")
        return

    st.caption(
        f"{evaluation.held_out:,} recorded readings were temporarily hidden. "
        f"{evaluation.compared:,} readings had a finite estimate from every selected method and were included in the scores."
    )
    show_table(
        evaluation.metrics,
        column_config={
            metric: st.column_config.NumberColumn(alignment="left", format="%.4g") for metric in ("MAE", "RMSE")
        },
    )
    if evaluation.compared < evaluation.held_out:
        st.warning("Readings without a finite estimate from every selected method were excluded from the MAE and RMSE scores.")

    scores = evaluation.metrics.set_index("Method")
    for metric in ("MAE", "RMSE"):
        values = scores[metric]
        if len(methods) < 2 or values.isna().any():
            continue
        best = values.index[np.isclose(values, values.min(), rtol=1e-12, atol=1e-12)].tolist()
        if len(best) == 1:
            st.write(f"{best[0]} had the lowest {metric} on the evaluated readings.")
        else:
            st.write(f"{', '.join(best)} tied for the lowest {metric} on the evaluated readings.")
    with st.expander("Held-out readings and errors"):
        details = evaluation.details.copy()
        details.insert(0, "Timestamp", timestamps.iloc[details.index].to_numpy())
        show_table(details, height=315)


def show_dataset_recovery(workspace, filename, go) -> None:
    st.title("Dataset Recovery")
    st.caption(filename)
    data, original = workspace.data, workspace.original
    readings = data.readings
    sensors = readings.columns.tolist()
    sensor_col, method_col, heatmap_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    sensor = sensor_col.selectbox("Sensor", sensors, index=sensors.index(workspace.sensor),
                                  key="dataset_sensor", format_func=sensor_label)
    modes = (*METHODS, COMPARE)
    default_mode = workspace.mode if workspace.mode in modes else COMPARE
    mode = method_col.selectbox("Interpolation method", modes, index=modes.index(default_mode))
    heatmap_col.button("Open sensor heatmap", on_click=go, args=("Recovery Heatmap", sensor))
    workspace.sensor, workspace.mode = sensor, mode
    label = sensor_label(sensor)
    selected = readings[sensor]
    missing = selected.isna()
    values = selected.to_numpy()
    missing_count = int(missing.sum())
    if data.warnings:
        with st.expander("Dataset validation messages", expanded=True):
            for warning in data.warnings:
                st.warning(warning)
    with st.expander("Dataset preview"):
        show_table(original.head(20))
        st.caption(f"Showing the first {min(len(original), 20):,} records in their original order.")

    methods = comparison_methods(mode, key="dataset_comparison_methods")
    ready = len(methods) >= (2 if mode == COMPARE else 1)
    if any(method in NEWTON_METHODS for method in methods):
        st.caption("Newton methods use up to four evenly spaced original readings near each gap. With two points, the estimate is linear.")
    if st.button("Apply interpolation", icon=":material/auto_fix_high:", type="primary", disabled=not ready):
        for method in methods:
            workspace.apply(method, (sensor,))
    results = {method: workspace.results[method][sensor] for method in methods
               if sensor in workspace.results.get(method, {})}
    analysis_tab, recovery_tab, chart_tab, accuracy_tab, export_tab = st.tabs(
        ("Overview", "Recovery Results", "Visualization", "Accuracy", "Export"),
        key="dataset_panels", on_change="rerun",
    )
    with analysis_tab:
        with st.container(key="analysis_layout"):
            summary_column, detail_column = st.columns([1.55, 1], gap="medium")
        with summary_column, st.container(border=True, key="gap_summary"):
            st.subheader("Missing readings by sensor")
            show_table(
                missing_summary(readings), height=350,
                column_config={
                    "Missing %": st.column_config.ProgressColumn(
                        "Missing %", format="%.2f%%", min_value=0, max_value=100,
                    ),
                },
            )
        with detail_column, st.container(border=True, key="sensor_detail"):
            st.subheader(label)
            col1, col2, col3 = st.columns(3)
            col1.metric("Available", f"{len(selected) - missing_count:,}")
            col2.metric("Missing", f"{missing_count:,}")
            col3.metric("Missing %", f"{100 * missing_count / len(selected):.2f}%")
            with st.expander("Timestamps of missing readings"):
                if missing_count:
                    show_table(
                        original.loc[selected.index[missing.to_numpy()], [data.time_column]],
                        height=250,
                    )
                else:
                    st.write("All readings are available.")
            with st.expander("Recent sensor readings", expanded=True):
                show_table(
                    original.loc[data.timestamps.index[-50:], [data.time_column, sensor]], height=300,
                )

        with st.expander(f"{label} recovery activity"):
            entries = [(time, message) for time, message, name in workspace.activity
                       if name == sensor or (name is None and "reconstructed" in message)]
            for time, message in entries:
                st.caption(f"{time:%H:%M:%S} UTC · {message}")
            if not entries:
                st.caption("Apply interpolation to record a recovery event.")

    have_results = ready and len(results) == len(methods)
    result_table = (
        sensor_results(original, data, sensor, results) if have_results and (recovery_tab.open or export_tab.open) else None
    )
    with recovery_tab:
        if recovery_tab.open and result_table is not None:
            with st.container(key="recovery_results"):
                st.subheader(f"{label} recovery results")
                for method, result in results.items():
                    recovered = int((result.status == RECOVERED).sum())
                    st.write(f"**{method}** · {recovered:,} recovered · {missing_count - recovered:,} still missing")
                    reasons = pd.Series(result.status[missing.to_numpy()]).value_counts()
                    for status, count in reasons.items():
                        if status == INVALID:
                            st.warning(f"{method}: {count:,} estimates were numerically invalid.")
                        elif status != RECOVERED:
                            st.caption(f"{method}: {status.lower()} ({count:,}).")
            if missing_count:
                display = result_table.loc[selected.index[missing.to_numpy()]].copy()
                display["Original"] = "Missing"
                for method in results:
                    display[method] = pd.to_numeric(display[method], errors="coerce")
                show_table(display, height=280, column_config={
                    name: st.column_config.NumberColumn(alignment="left", format="%.6g")
                    for name in display if name in results or " − " in name
                })
                if len(results) > 1:
                    st.caption("Difference columns subtract the second named estimate from the first. They appear when both methods recovered the gap.")
            else:
                st.info("All readings for this sensor are available.")
        else:
            st.caption("Apply the selected method to estimate the missing readings and enable a CSV download.")

    if chart_tab.open:
        with chart_tab, st.container(border=True, key="recovery_charts"):
            if have_results:
                st.pyplot(sensor_figure(data.timestamps, values, label, results))
            st.pyplot(sensor_figure(data.timestamps, values, label))

    with accuracy_tab, st.container(border=True, key="accuracy_card"):
        st.subheader(f"{label} accuracy evaluation")
        if accuracy_tab.open:
            defaults = methods if ready and mode == COMPARE else (
                DEFAULT_COMPARISON if mode not in NEWTON_METHODS else ("Linear", mode)
            )
            show_evaluation(data.hours, values, data.timestamps, defaults)

    if not export_tab.open:
        return
    with export_tab, st.container(border=True, key="sensor_export"):
        st.subheader(f"{label} CSV export")
        stem = Path(filename).stem
        if result_table is not None:
            method_slug = "_vs_".join(normalized(method) for method in methods)
            download_csv("Download sensor CSV", result_table, f"{stem}_{normalized(sensor)}_{method_slug}.csv")
        else:
            st.info("Apply interpolation for this sensor to create its download.")

    with export_tab, st.container(border=True, key="batch_export"):
        st.subheader("Recover all sensors")
        all_method = mode if mode in METHODS else st.radio("All-sensor interpolation method", METHODS, horizontal=True)
        if st.button("Recover all sensors", type="primary"):
            workspace.apply(all_method, tuple(sensors), batch=True)
        if all_method in workspace.batches:
            completed, summary = recover_all(original, data, all_method, workspace.results[all_method])
            remaining = int(summary["Remaining Missing"].sum())
            recovered = int(summary["Recovered"].sum())
            st.success(f"{all_method}: {recovered:,} readings recovered across {len(summary):,} sensors.")
            if remaining:
                st.info(f"{remaining:,} readings remain missing.")
            if summary["Numerically Invalid"].sum():
                st.warning("Numerically invalid estimates are counted in the recovery summary.")
            show_table(summary)
            download_csv("Download all-sensor CSV", completed, f"{stem}_all_sensors_{normalized(all_method)}.csv")
