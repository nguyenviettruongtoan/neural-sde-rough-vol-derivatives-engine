import numpy as np
from src.engines.native import rough, qe
from src.engines.simulation import shocks, control, numpy_rough
from src.pricing.vanilla import cos, black, implied

PARAMS = (0.04, 1.8, 0.04, 0.45, -0.7)


def test_hybrid():
    z = shocks(128, 32, 3, 17)
    args = (0.5, 0.1, 1.4, -0.7, 0.04)
    np.testing.assert_allclose(rough(z, *args), numpy_rough(z, *args), atol=1e-13)
    paths = rough(z, 1, 0.5, 1.0, -0.7, 0.04)
    expected = np.cumsum(z[:, :, 0] / np.sqrt(32) - 0.5 / 32, 1)
    np.testing.assert_allclose(np.log(paths[:, 1:, 1] / 0.04), expected, atol=1e-13)
    np.testing.assert_allclose(
        rough(z, 1, 0.5 - 1e-9, 1.0, -0.7, 0.04), paths, atol=1e-7
    )


def test_qe():
    sample = qe(shocks(25000, 64, 2, 32), 1, *PARAMS)
    assert sample[:, 1].min() >= 0
    s = sample[:, 0]
    assert abs(s.mean() - 1) < 0.004
    call = control(np.maximum(s - 1, 0), s)
    assert abs(call.mean() - cos(1, 1, PARAMS)) < 4 * call.std() / np.sqrt(len(call))


def test_parity_and_iv():
    for k in [0.9, 1.0, 1.1]:
        assert abs(black(k, 0.5, 0.2) - black(k, 0.5, 0.2, put=True) - (1 - k)) < 1e-10
        assert abs(cos(k, 1, PARAMS) - cos(k, 1, PARAMS, put=True) - (1 - k)) < 1e-10
        assert abs(implied(black(k, 0.5, 0.2), k, 0.5) - 0.2) < 1e-11
