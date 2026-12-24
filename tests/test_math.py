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


def test_fourier_reference():
    from scipy.integrate import quad
    from src.pricing.vanilla import characteristic

    for t in [7 / 365, 0.25, 1]:
        for k in [0.95, 1.0, 1.07]:
            # Lewis contour shifted halfway into the moment strip.
            integral = quad(
                lambda u: (
                    np.exp(-1j * u * np.log(k)) * characteristic(u - 0.5j, t, *PARAMS)
                ).real
                / (u * u + 0.25),
                0,
                np.inf,
                epsabs=1e-13,
                epsrel=1e-13,
                limit=300,
            )[0]
            assert (
                abs(cos(k, t, PARAMS, n=16384) - (1 - np.sqrt(k) * integral / np.pi))
                < 1e-10
            )


def test_ssvi():
    from src.pricing.surface import ssvi, violations, fit_ssvi

    t = np.array([7, 14, 30, 90, 180, 365])[:, None] / 365
    x = np.linspace(-0.5, 0.5, 401)
    w = ssvi(x, 0.04 * t, -0.7, 1.3, 0.4)
    theta, p = fit_ssvi(x, w)
    np.testing.assert_allclose(p, [-0.7, 1.3, 0.4], atol=1e-7)
    calls = black(np.exp(x), t, np.sqrt(w / t))
    assert not any(violations(np.exp(x), calls).values())
    calls[1, 200] = 0
    result = violations(np.exp(x), calls)
    assert result["calendar"] and result["butterfly"]


def test_rough_martingale():
    paths = rough(shocks(10000, 48, 3, 27), 0.5, 0.1, 1.4, -0.7, 0.04)
    assert abs(paths[:, -1, 0].mean() - 1) < 0.003


def test_iv_grid():
    import pytest

    for vol in [0.08, 0.24, 0.61, 1.4]:
        for t in [7 / 365, 0.25, 1]:
            for k in np.exp(np.linspace(-2, 2, 11) * vol * np.sqrt(t)):
                assert abs(implied(black(k, t, vol), k, t) - vol) < 1e-11
    with pytest.raises(ValueError):
        implied(0.2, 0.5, 1)


def test_variance_reduction():
    from src.engines.simulation import conditional, paired

    paths = rough(shocks(4096, 32, 3, 37), 0.25, 0.1, 1.4, -0.7, 0.04)
    plain = paired(np.maximum(paths[:, -1, 0] - 1, 0))
    turbo = conditional(paths, -0.7, [1])[:, 0]
    assert turbo.var() < plain.var()
    diff = turbo - plain
    assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(len(diff))
