import numpy as np
import pytest

from data_processing.missing_values import RECOVERED, estimate_at, reconstruct
from evaluation.accuracy import evaluate
from numerical_methods.newton_interpolation import NEWTON_METHODS, newton_calculation


@pytest.mark.parametrize("method, expected_p", [("Newton Forward", 1.5), ("Newton Backward", -1.5)])
def test_cubic_and_difference_terms(method, expected_p):
    x = np.array([0., 2., 4., 6.])
    y = x**3 - 2*x + 1
    estimate = estimate_at(x, y, 3., method)
    assert estimate.status == RECOVERED
    assert estimate.anchors == (0, 1, 2, 3)
    assert estimate.degree == 3
    assert estimate.value == pytest.approx(22)
    assert estimate.newton.step == 2
    assert estimate.newton.p == expected_p
    base = 0 if method == "Newton Forward" else -1
    assert estimate.newton.differences == tuple(np.diff(y, order)[base] for order in range(4))


@pytest.mark.parametrize("method", NEWTON_METHODS)
def test_recovery_uses_spaced_originals_and_reduces_order(method):
    x = np.arange(7, dtype=float)
    readings = np.where(x % 2 == 0, x**3, np.nan)
    result = reconstruct(x, readings, method)
    np.testing.assert_allclose(result.values, x**3, atol=1e-12)
    x = np.array([0., 1., 3., 8.])
    y = np.array([0., 10., 30., 80.])
    estimate = estimate_at(x, y, 2., method)
    assert estimate.anchors == (1, 2)
    assert estimate.value == pytest.approx(20)
    with pytest.raises(ValueError, match="equally spaced"):
        newton_calculation(2., x, y)


def test_selected_accuracy_methods_share_targets():
    hours = np.arange(30, dtype=float)
    readings = hours**2
    methods = ("Newton Backward", "Linear", "Newton Forward")
    result = evaluate(hours, readings, methods=methods, holdout_percent=20)
    assert result.held_out == result.compared == 6
    assert result.metrics["Method"].tolist() == list(methods)
    assert result.details["Included in scores"].all()
    np.testing.assert_array_equal(result.details["Actual"], readings[result.details.index])
    assert result.metrics.set_index("Method").loc["Linear", "RMSE"] > 0
