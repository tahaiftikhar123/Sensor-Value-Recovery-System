"""Dataset recovery panels."""

from pathlib import Path

import pandas as pd
import streamlit as st

from data_processing.missing_values import INVALID, METHODS, RECOVERED, missing_summary, recover_all, sensor_label, sensor_results
from data_processing.validation import normalized
from evaluation.accuracy import evaluate
from visualization.dashboard import download_csv
from visualization.graphs import sensor_figure
from visualization.laboratory import COMPARE


def show_evaluation(hours, readings) -> None:
    evaluation = evaluate(hours, readings)
    if not evaluation.held_out:
        st.info("Accuracy evaluation needs at least three recorded readings.")
        return

    st.caption(
        f"{evaluation.held_out:,} recorded readings were temporarily hidden. "
        f"Both methods were scored on the same {evaluation.compared:,} readings with finite estimates."
    )
    st.dataframe(
        evaluation.metrics, hide_index=True,
        column_config={metric: st.column_config.NumberColumn(format="%.4g") for metric in ("MAE", "RMSE")},
    )
    if evaluation.compared < evaluation.held_out:
        st.warning("Some held-out readings had an invalid estimate and were excluded from both scores.")

    scores = evaluation.metrics.set_index("Method")
    for metric in ("MAE", "RMSE"):
        values = scores[metric]
        if values.isna().any():
            st.caption(f"{metric} comparison is unavailable.")
        elif values.nunique() == 1:
            st.write(f"Both methods tied on {metric} for the evaluated readings.")
        else:
            st.write(f"{values.idxmin()} had the lower {metric} on the evaluated readings.")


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
    mode = method_col.selectbox("Interpolation method", modes, index=modes.index(workspace.mode))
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
        st.dataframe(original.head(20), hide_index=True)
        st.caption(f"Showing the first {min(len(original), 20):,} records in their original order.")

    methods = METHODS if mode == COMPARE else (mode,)
    if st.button("Apply interpolation", icon=":material/auto_fix_high:", type="primary"):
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
            st.dataframe(
                missing_summary(readings), hide_index=True, height=350,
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
                    st.dataframe(
                        original.loc[selected.index[missing.to_numpy()], [data.time_column]],
                        hide_index=True, height=250,
                    )
                else:
                    st.write("All readings are available.")
            with st.expander("Recent sensor readings", expanded=True):
                st.dataframe(
                    original.loc[data.timestamps.index[-50:], [data.time_column, sensor]], hide_index=True, height=300,
                )

        with st.expander(f"{label} recovery activity"):
            entries = [(time, message) for time, message, name in workspace.activity
                       if name == sensor or (name is None and "reconstructed" in message)]
            for time, message in entries:
                st.caption(f"{time:%H:%M:%S} UTC · {message}")
            if not entries:
                st.caption("Apply interpolation to record a recovery event.")

    result_table = sensor_results(original, data, sensor, results) if results and (recovery_tab.open or export_tab.open) else None
    with recovery_tab:
        if recovery_tab.open and result_table is not None:
            with st.container(key="recovery_results"):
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
                st.dataframe(display, hide_index=True, height=240, column_config={
                    name: st.column_config.NumberColumn(format="%.6g")
                    for name in (*results, "Lagrange − Linear") if name in display
                })
            else:
                st.info("All readings for this sensor are available.")
        else:
            st.caption("Apply the selected method to estimate the missing readings and enable a CSV download.")

    if chart_tab.open:
        with chart_tab, st.container(border=True, key="recovery_charts"):
            if results:
                st.pyplot(sensor_figure(data.timestamps, values, label, results))
            st.pyplot(sensor_figure(data.timestamps, values, label))

    with accuracy_tab, st.container(border=True, key="accuracy_card"):
        st.subheader(f"{label} accuracy evaluation")
        if accuracy_tab.open:
            show_evaluation(data.hours, values)

    if not export_tab.open:
        return
    with export_tab, st.container(border=True, key="sensor_export"):
        st.subheader(f"{label} CSV export")
        stem = Path(filename).stem
        if result_table is not None:
            method_slug = "linear_vs_lagrange" if mode == COMPARE else mode.lower()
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
            st.dataframe(summary, hide_index=True)
            download_csv("Download all-sensor CSV", completed, f"{stem}_all_sensors_{all_method.lower()}.csv")
