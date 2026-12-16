import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom, norm, t

from crashrisk.engine import estimate
from crashrisk.fit import fit_t


def close(result, exact):
    assert abs(result["probability"] - exact) < 4.5 * result["std_error"]


def equal_correlation(n, rho):
    return np.full((n, n), rho) + np.eye(n) * (1 - rho)


def one_factor(n, k, rho, x):
    """Exact normal answer: given the common factor, crashes are independent."""
    def given(f):
        p = norm.cdf((-x - np.sqrt(rho) * f) / np.sqrt(1 - rho))
        return binom.sf(k - 1, n, p) * norm.pdf(f)
    return quad(given, -12, 12, epsabs=1e-16, epsrel=1e-10, limit=300, points=[-6, -4, -2, 0])[0]


@pytest.mark.parametrize("method", ["plain", "importance"])
def test_one_asset_matches_student_t(method):
    close(estimate([0.0], [[1.0]], 4.0, 1, 3.0, method=method), t.cdf(-3, 4))


@pytest.mark.parametrize("k,x,method", [(3, 1.0, "plain"), (5, 2.0, "plain"), (5, 2.0, "importance"),
                                        (8, 4.0, "importance")])
def test_joint_normal_crashes_match_integration(k, x, method):
    close(estimate(np.zeros(10), equal_correlation(10, 0.5), 0.0, k, x, method=method),
          one_factor(10, k, 0.5, x))


def test_both_methods_agree_for_joint_t_crashes():
    args = (np.full(6, 0.1), equal_correlation(6, 0.4), 4.0, 4, 3.0)
    plain, smart = estimate(*args, trials=8_000_000, method="plain"), estimate(*args)
    gap = np.hypot(plain["std_error"], smart["std_error"])
    assert abs(plain["probability"] - smart["probability"]) < 4.5 * gap
    assert smart["std_error"] < plain["std_error"]


@pytest.mark.parametrize("method", ["plain", "importance"])
def test_answer_is_identical_for_any_thread_count(method):
    runs = [estimate(np.zeros(5), equal_correlation(5, 0.3), 5.0, 3, 1.5, 300_001, n, method=method)
            for n in (1, 3, 8)]
    assert len({(r["probability"], r["std_error"]) for r in runs}) == 1


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        estimate([0, 0], [[1, 2], [2, 1]], 0.0, 1, 1)
    with pytest.raises(ValueError, match="invalid argument"):
        estimate([0.0], [[1.0]], 0.0, 2, 1)


def test_fit_recovers_heavy_tails():
    rng = np.random.default_rng(3)
    scale = equal_correlation(4, 0.6)
    z = rng.multivariate_normal(np.zeros(4), scale, 20000)
    sample = z * np.sqrt(4 / rng.chisquare(4, 20000))[:, None]
    _, fitted, dof = fit_t(sample)
    assert dof == pytest.approx(4, rel=0.08)
    assert np.allclose(fitted, scale, atol=0.05)
