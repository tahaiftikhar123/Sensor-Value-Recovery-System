from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from data_processing.data_loader import load_csv
from data_processing.missing_values import BOUNDARY, RECORDED, estimate_at
from data_processing.simulator import Simulation
from data_processing.validation import validate_data
from data_processing.workspace import Workspace, status_counts
from visualization.heatmap import heatmap_cells
from visualization.laboratory import DEFAULT_POINTS, prepare_points


def example():
    original = load_csv(b"timestamp,temperature,pressure\n2024-01-01 4:00,31,104\n2024-01-01 0:00,25,100\n"
                        b"2024-01-01 2:00,,102\n2024-01-01 1:00,27,101\n2024-01-01 6:00,90,106\n")
    return original, validate_data(original, "timestamp")


def test_simulation_waits_for_the_next_bracket_and_retains_anchors():
    original, data = example()
    untouched = original.copy(deep=True)
    sim = Simulation(data)
    assert sim.schedule("pressure", 1) == 1
    for _ in range(3):
        assert sim.advance("Linear", True)
    assert sim.position == 3 and (2, 0) in sim.pending
    assert (2, 0) not in sim.estimates
    assert np.isnan(sim.visible[3:]).all()
    sim.advance("Linear", True)
    estimate = sim.estimates[2, 0]
    assert estimate.value == pytest.approx(27 + 4 / 3)
    assert estimate.anchors == (1, 3)
    assert np.isnan(sim.visible[2, 0])
    assert sim.hidden == {(0, 1): 100}
    sim.advance("Lagrange", True)
    assert sim.estimates[2, 0] is estimate
    assert (0, 1) not in sim.estimates
    assert not sim.advance("Linear", True)
    pd.testing.assert_frame_equal(original, untouched)


def test_simulation_failures_playback_manual_recovery_and_reset():
    _, data = example()
    first, second = Simulation(data), Simulation(data)
    assert first.schedule("pressure", 5, .6) == second.schedule("pressure", 5, .6)
    assert first.planned == second.planned
    replay = Simulation(data)
    assert not replay.tick(1, 1, "Linear", True)
    replay.running = True
    assert replay.tick(1, 1, "Linear", False)
    assert not replay.tick(1, 1, "Linear", False)
    assert replay.schedule("pressure", 2) == 2
    assert replay.tick(2, 1, "Linear", False)
    replay.running = False
    assert not replay.tick(3, 1, "Linear", False)
    replay.advance("Linear", False)
    replay.advance("Linear", False)
    assert not replay.estimates
    assert replay.recover("Linear") == 3
    assert replay.estimates[1, 1].anchors == (0, 3)
    assert replay.estimates[2, 1].anchors == (0, 3)
    reset = Simulation(data)
    assert reset.position == 0 and not reset.estimates and not reset.hidden


def test_lagrange_lab_metadata_matches_actual_calculation():
    points = pd.DataFrame(DEFAULT_POINTS, columns=["x", "y"])
    x, y = prepare_points(points)
    linear, lagrange = (estimate_at(x, y, 3., method) for method in ("Linear", "Lagrange"))
    assert linear.value == 24.0
    assert lagrange.value == pytest.approx(23.625)
    assert tuple(lagrange.anchors) == (0, 1, 2, 3)
    assert sum(lagrange.contributions) == pytest.approx(lagrange.value)
    assert lagrange.degree == 3
    assert estimate_at(x, y, 3., "Lagrange", 2).value == linear.value
    assert estimate_at(x, y, 8., "Linear").status == BOUNDARY
    assert estimate_at(x, y, 2., "Lagrange").status == RECORDED
    points.loc[1, "y"] = 30
    x, y = prepare_points(points)
    assert estimate_at(x, y, 3., "Linear").value == 26.
    points.loc[1, "x"] = 0
    with pytest.raises(ValueError, match="distinct"):
        prepare_points(points)


def test_heatmap_counts_filters_and_coordinates_follow_shared_recovery():
    original, data = example()
    workspace = Workspace(("original",), original, data, "temperature")
    recorded = data.readings.notna().to_numpy()
    workspace.apply("Lagrange", ("temperature",))
    recovered = workspace.recovered_mask("Lagrange").to_numpy()
    before = heatmap_cells(recorded, recovered, [0], 1, 4, after=False, replay=False)
    after = heatmap_cells(recorded, recovered, [0], 1, 4, after=True, replay=False)
    assert before == [(0, 1, "Recorded"), (0, 2, "Missing"), (0, 3, "Recorded")]
    assert after == [(0, 1, "Recorded"), (0, 2, "Reconstructed"), (0, 3, "Recorded")]
    assert heatmap_cells(recorded, recovered, [0], 2, 3, after=True, replay=True) == [(0, 2, "Reconstructed")]
    assert heatmap_cells(recorded, np.zeros_like(recovered), [0], 2, 3, after=True, replay=True) == [(0, 2, "Pending")]
    assert status_counts(recorded, recovered) == (1, 1, 0, 100.)
    assert not workspace.recovered_mask("Linear").to_numpy().any()
    replacement = Workspace(("replacement",), original, data, "temperature")
    assert not replacement.recovered_mask("Lagrange").to_numpy().any()


def test_navigation_shared_recovery_and_step_regression():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    assert not app.exception
    assert app.metric[0].value == "15"
    assert app.metric[2].value == "1,147"
    app.button(key="open_pressure").click().run()
    assert not app.exception
    assert app.selectbox(key="dataset_sensor").value == "pressure"
    next(button for button in app.button if button.label == "Apply interpolation").click().run()
    assert "pressure" in app.session_state["workspace"].results["Linear"]
    app.radio(key="page").set_value("Control Room").run()
    assert int(app.metric[3].value.replace(",", "")) > 0
    next(button for button in app.button if button.label == "Recover All Sensors").click().run()
    assert app.metric[3].value == "1,147"
    app.radio(key="page").set_value("Recovery Heatmap").run()
    assert not app.exception
    app.radio(key="page").set_value("Interpolation Laboratory").run()
    assert not app.exception
    assert app.metric[0].value == "24"
    # The laboratory image travels in the app response rather than a server-local media URL.
    assert any("data:image/png;base64,iVBOR" in item.proto.body for item in app.get("html"))
    app.radio(key="page").set_value("Live Simulator").run()
    next(button for button in app.button if button.label == "Step Forward").click().run()
    assert not app.exception
    assert app.session_state["simulation"].position == 1
    next(button for button in app.button if button.label == "Reset").click().run()
    assert app.session_state["simulation"].position == 0
    assert "Linear" in app.session_state["workspace"].batches


def test_heatmap_recovers_selected_method_on_demand_and_keeps_original_view():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.radio(key="page").set_value("Recovery Heatmap").run()
    workspace = app.session_state["workspace"]
    assert not workspace.results
    assert app.metric[1].value == "27"
    assert app.metric[2].value == "0"

    next(widget for widget in app.radio if widget.label == "View").set_value("After Recovery").run()
    assert not app.exception
    assert app.metric[2].value == "27"
    assert app.metric[3].value == "0"
    assert "Linear" in workspace.batches

    next(widget for widget in app.radio if widget.label == "View").set_value("Original Dataset").run()
    assert app.metric[2].value == "0"
    assert app.metric[3].value == "27"
    app.selectbox(key="heat_sensor").select("temperature").run()
    next(widget for widget in app.selectbox if widget.label == "Dataset method").select("Lagrange").run()
    assert "Lagrange" not in workspace.results

    next(widget for widget in app.radio if widget.label == "View").set_value("After Recovery").run()
    assert not app.exception
    assert app.metric[2].value == "4"
    assert list(workspace.results["Lagrange"]) == ["temperature"]
    assert "Lagrange" not in workspace.batches


def test_newton_pair_selection_updates_recovery_and_accuracy_tables():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.radio(key="page").set_value("Dataset Recovery").run()
    next(widget for widget in app.selectbox if widget.label == "Interpolation method").select("Compare methods").run()
    selected = ["Linear", "Newton Forward"]
    app.multiselect(key="dataset_comparison_methods").set_value(selected).run()
    next(button for button in app.button if button.label == "Apply interpolation").click().run()

    app.session_state["dataset_panels"] = "Recovery Results"
    app.run()
    assert not app.exception
    table = next(item.value for item in app.dataframe if "Newton Forward − Linear" in item.value)
    np.testing.assert_allclose(table["Newton Forward − Linear"], table["Newton Forward"] - table["Linear"])

    app.session_state["dataset_panels"] = "Accuracy"
    app.run()
    methods = next(widget for widget in app.multiselect if widget.label == "Methods to evaluate")
    assert methods.value == selected
    methods.set_value(["Lagrange", "Newton Backward"]).run()
    assert not app.exception
    metrics = next(item.value for item in app.dataframe if "RMSE" in item.value)
    assert metrics["Method"].tolist() == ["Lagrange", "Newton Backward"]
    assert metrics["Evaluated"].nunique() == 1
    assert not any("tied for the lowest Predictions" in item.value for item in app.markdown)


def test_after_recovery_replay_leaves_unarrived_gap_pending():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    sim = app.session_state["simulation"]
    sim.advance("Linear", True)
    sim.schedule("temperature", 1)
    sim.advance("Linear", True)
    app.radio(key="page").set_value("Recovery Heatmap").run()
    next(widget for widget in app.selectbox if widget.label == "Source").select("Live replay").run()
    next(widget for widget in app.radio if widget.label == "View").set_value("After Recovery").run()
    assert not app.exception
    assert sim.position == 2 and (1, 0) in sim.pending and not sim.estimates
    assert not app.session_state["workspace"].results
