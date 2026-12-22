"""Explore interpolation with editable observations and actual calculation terms."""

from base64 import b64encode
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from data_processing.missing_values import METHODS, RECORDED, RECOVERED, estimate_at, sensor_label
from numerical_methods.lagrange_interpolation import lagrange_interpolate
from visualization.dashboard import TABLE_ROW_HEIGHT, show_table
from visualization.graphs import COLORS

DEFAULT_POINTS = ((0.0, 20.0), (2.0, 26.0), (4.0, 22.0), (6.0, 34.0))
COMPARE = "Compare both methods"


def prepare_points(points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = points[["x", "y"]].dropna(how="all").to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Enter at least two complete observations with finite x and y values.")
    values = values[np.argsort(values[:, 0])]
    x, y = values.T
    if len(np.unique(x)) != len(x):
        raise ValueError("Each observation needs a distinct x-value.")
    if not np.isfinite(float(x[-1]) - float(x[0])):
        raise ValueError("The x-value range is too large to interpolate.")
    return x, y


def calculation_details(estimate, x, y, timestamps=None) -> None:
    if estimate.status != RECOVERED:
        return
    with st.expander(f"{estimate.method} calculation"):
        anchors = list(estimate.anchors)
        details = pd.DataFrame({
            "x": x[anchors], "Observed y": y[anchors], "Weight": estimate.weights,
            "Contribution": estimate.contributions,
        })
        if timestamps is not None:
            details.insert(0, "Anchor time (UTC)", timestamps.iloc[anchors].to_numpy())
            st.caption("x is elapsed hours from the first dataset timestamp.")
        st.caption(f"Target x = {estimate.target:.12g} · {len(anchors)} anchors · degree {estimate.degree}")
        if estimate.method == "Linear":
            x0, x1 = x[anchors]
            y0, y1 = y[anchors]
            st.latex(r"y=y_0+\frac{x-x_0}{x_1-x_0}(y_1-y_0)")
            st.code(f"{y0:.10g} + (({estimate.target:.10g} − {x0:.10g}) / ({x1:.10g} − {x0:.10g})) × ({y1:.10g} − {y0:.10g}) = {estimate.value:.10g}", language=None)
        else:
            st.latex(r"L_i(x)=\prod_{j\ne i}\frac{x-x_j}{x_i-x_j},\qquad P(x)=\sum_i y_iL_i(x)")
            st.write(" + ".join(f"({term:.10g})" for term in estimate.contributions) + f" = **{estimate.value:.10g}**")
        show_table(details, column_config={
            name: st.column_config.NumberColumn(alignment="left", format="%.8g")
            for name in ("x", "Observed y", "Weight", "Contribution")
        })


def laboratory_figure(x, y, target, estimates, count):
    fig = Figure(figsize=(8, 3.8), layout="constrained", facecolor="white")
    ax = fig.subplots()
    ax.axvline(target, color="#78958D", linestyle="--", linewidth=1.2, label="Target x")
    if "Linear" in estimates:
        ax.plot(x, y, color=COLORS["Linear"], linewidth=2, label="Piecewise linear")
    if "Lagrange" in estimates:
        estimate = estimates["Lagrange"]
        anchors = list(estimate.anchors)
        if estimate.status == RECORDED:
            i = min(anchors[0], len(x) - 2)
            adjacent = float(x[i]) + (float(x[i+1]) - float(x[i])) / 2
            anchors = list(estimate_at(x, y, adjacent, "Lagrange", count).anchors)
        if len(anchors) > 1:
            xs, ys = x[anchors], y[anchors]
            domain = np.linspace(xs[0], xs[-1], 160)
            try:
                ax.plot(domain, [lagrange_interpolate(float(point), xs, ys) for point in domain],
                        color=COLORS["Lagrange"], linewidth=2, label="Local Lagrange")
            except (ArithmeticError, ValueError):
                pass
    ax.scatter(x, y, s=36, color="#344F5D", label="Recorded observations", zorder=3)
    if len(estimates):
        anchors = sorted({index for estimate in estimates.values() if estimate.status == RECOVERED for index in estimate.anchors})
        if anchors:
            ax.scatter(x[anchors], y[anchors], s=87, facecolor="none", edgecolor="#5A8578", label="Selected anchors", zorder=4)
    for method, estimate in estimates.items():
        if estimate.status == RECOVERED:
            ax.scatter([target], [estimate.value], s=65, marker="o" if method == "Linear" else "^",
                       color=COLORS[method], zorder=5, label=f"{method} estimate")
    ax.set(xlabel="Independent variable x", ylabel="Observed value y")
    ax.legend(loc="best", fontsize=9, ncols=2)
    ax.grid(axis="y", color="#E1ECE8")
    ax.spines[["right", "top"]].set_visible(False)
    return fig


def show_laboratory_chart(figure: Figure) -> None:
    # Send the chart with the Streamlit session so a separate media request cannot miss it.
    with BytesIO() as png:
        figure.savefig(png, format="png", dpi=130)
        encoded = b64encode(png.getvalue()).decode("ascii")
    st.html(
        '<img class="laboratory-chart" alt="Interpolation curves, recorded points and selected target" '
        f'src="data:image/png;base64,{encoded}">'
    )


def replace_points(points, sensor: str | None = None) -> None:
    st.session_state.lab_points = points
    st.session_state.lab_base = points
    st.session_state.lab_sensor = sensor
    st.session_state.lab_revision = st.session_state.get("lab_revision", 0) + 1
    st.session_state.pop("lab_target", None)
    st.session_state.pop("lab_hidden", None)


def show_laboratory(workspace) -> None:
    st.title("Interactive Interpolation Laboratory")
    st.caption("Edit observations and examine the weights each method assigns around the target.")
    state = st.session_state
    if "lab_points" not in state:
        replace_points(pd.DataFrame(DEFAULT_POINTS, columns=["x", "y"]))
    if "lab_base" not in state:
        state.lab_base = state.lab_points
    options, results = st.columns([2, 3], gap="medium")
    with options, st.container(border=True):
        source = state.get("lab_sensor")
        st.subheader(f"{source} observations" if source else "Known observations")
        st.caption("Double-click a cell to edit it. Choose a target x between the known points.")
        editor_key = f"lab_editor_{state.lab_revision}"
        edited = st.data_editor(
            state.lab_base, num_rows="dynamic", hide_index=True, key=editor_key,
            row_height=TABLE_ROW_HEIGHT,
            column_config={
                "x": st.column_config.NumberColumn(
                    "X (hours)" if source else "X", width="medium", alignment="left", format="%.9g",
                ),
                "y": st.column_config.NumberColumn("Y (reading)", width="medium", alignment="left", format="%.9g"),
            },
        )
        for i in state.get(editor_key, {}).get("deleted_rows", []):
            point = state.lab_base.iloc[i]
            if pd.notna(point.x) and pd.notna(point.y):
                hidden = state.setdefault("lab_hidden", {})
                hidden[float(point.x)] = float(point.y)
        state.lab_points = edited
        left, right = st.columns(2)
        if left.button("Reset points", width="stretch"):
            replace_points(pd.DataFrame(DEFAULT_POINTS, columns=["x", "y"]))
            st.rerun()
        if workspace:
            sensor = workspace.sensor
            known = workspace.data.readings[sensor].notna().to_numpy()
            indices = np.flatnonzero(known)[-8:]
            if right.button("Load sensor points", disabled=len(indices) < 2, width="stretch",
                            help=f"Load the latest recorded {sensor_label(sensor)} readings"):
                replace_points(pd.DataFrame({
                    "x": workspace.data.hours[indices], "y": workspace.data.readings[sensor].iloc[indices].to_numpy(),
                }), sensor_label(sensor))
                st.rerun()
        mode = st.selectbox("Interpolation", [COMPARE, *METHODS], key="lab_method")
        count = st.selectbox("Lagrange points", (2, 3, 4), index=2, key="lab_count", disabled=mode == "Linear")
        try:
            x, y = prepare_points(edited)
        except ValueError as error:
            st.warning(str(error))
            return
        low, high = float(x[0]), float(x[-1])
        span = high - low
        target = min(high, max(low, state.get("lab_target", low + span / 2)))
        step = min(span, max(span / 200, abs(np.spacing(target))))
        bounds_key = f"{state.lab_revision}_{low}_{high}"
        slider_key, input_key = f"lab_slider_{bounds_key}", f"lab_input_{bounds_key}"
        state.setdefault(slider_key, target)
        state.setdefault(input_key, target)

        def synchronize(origin, destination):
            state.lab_target = state[origin]
            state[destination] = state[origin]

        # Extremely small or large numeric domains exceed the browser slider's precision.
        if 1e-12 <= span <= 1e12 and max(abs(low), abs(high)) <= 1e12:
            st.slider("Target position", low, high, step=step, key=slider_key,
                      on_change=synchronize, args=(slider_key, input_key), format="%.9g")
        target = st.number_input("Target x", low, high, value=None, step=step, key=input_key,
                                 on_change=synchronize, args=(input_key, slider_key), format="%.12g")
        state.lab_target = target

    with results, st.container(border=True):
        methods = METHODS if mode == COMPARE else (mode,)
        estimates = {method: estimate_at(x, y, target, method, count) for method in methods}
        if max(np.max(np.abs(x)), np.max(np.abs(y))) < 1e150:
            show_laboratory_chart(laboratory_figure(x, y, target, estimates, count))
        else:
            st.caption("The observation range is too large to plot at readable scale.")
        with st.container(key="lab_estimates"):
            columns = st.columns(len(methods) + int(mode == COMPARE), gap="small", vertical_alignment="top")
        for column, (method, estimate) in zip(columns, estimates.items()):
            column.metric(f"{method} value", f"{estimate.value:.9g}" if np.isfinite(estimate.value) else "—")
            if estimate.status == RECORDED:
                column.caption("Existing observation")
            elif estimate.status == RECOVERED:
                column.caption(f"{len(estimate.anchors)} points · degree {estimate.degree}")
            else:
                column.caption(estimate.status)
        if mode == COMPARE:
            difference = abs(estimates["Linear"].value - estimates["Lagrange"].value)
            columns[-1].metric("Absolute difference", f"{difference:.9g}" if np.isfinite(difference) else "—")
        hidden = state.get("lab_hidden", {})
        if target in hidden and target not in x:
            for method, estimate in estimates.items():
                if estimate.status == RECOVERED:
                    st.write(f"{method} held-out actual {hidden[target]:.9g} · Absolute error {abs(estimate.value - hidden[target]):.9g}")
        elif mode == COMPARE:
            st.caption("Accuracy requires a known target value. Higher polynomial degree can amplify changes near a gap.")
        for estimate in estimates.values():
            calculation_details(estimate, x, y)
