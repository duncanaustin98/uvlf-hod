"""Tests for the floor of the scatter of the central occupation,

    sigma(Mh) = s + w ln(1 + exp((L(Mh) - s) / w)),   s = sigma_min,

which tends smoothly to ``s`` (default ``config.SIGMA_MIN`` = 0.3) instead
of 0, for a mass-dependent and a constant scatter alike.
"""

import numpy as np
import pytest

from halogal import HODModel
from halogal.config import SIGMA_LOGMH_PIVOT, SIGMA_MIN, SIGMA_SOFTPLUS_WIDTH
from halogal.model import MstarHODModel, Observables

MH = np.logspace(8, 14, 200)
W = SIGMA_SOFTPLUS_WIDTH


def test_default_floor_is_config_value():
    assert SIGMA_MIN == 0.3
    assert HODModel(z=7.0).sigma_min == SIGMA_MIN
    assert "sigma_min=0.3" in repr(HODModel(z=7.0))


def test_floor_approached_smoothly_with_slope():
    # a line falling from ~1.6 to well below the floor
    m = HODModel(z=7.0, sigma_UV=0.8, dsigma_UV_dlogMh=-0.5)
    sig = m.scatter(MH)
    line = 0.8 - 0.5 * (np.log10(MH) - SIGMA_LOGMH_PIVOT)
    assert np.all(sig > 0.3)
    assert np.all(np.diff(sig) < 0)                        # monotonic
    assert sig[-1] == pytest.approx(0.3, abs=1e-6)          # line << floor
    assert sig[0] == pytest.approx(line[0], abs=1e-6)       # line >> floor
    i = np.argmin(np.abs(line - 0.3))                       # at the floor
    assert sig[i] == pytest.approx(0.3 + W * np.log(2) + (line[i] - 0.3) / 2,
                                   abs=2e-3)
    assert np.all(np.isfinite(np.gradient(sig, np.log10(MH))))


def test_constant_scatter_floored_and_scalar():
    lo = HODModel(z=7.0, sigma_UV=0.05).scatter(MH)
    hi = HODModel(z=7.0, sigma_UV=0.8).scatter(MH)
    assert np.isscalar(lo) and np.isscalar(hi)
    assert lo == pytest.approx(0.3, abs=1e-3)
    assert hi == pytest.approx(0.8, abs=1e-4)


def test_zero_floor_restores_earlier_behaviour():
    m = HODModel(z=7.0, sigma_UV=0.05, sigma_min=0.0)
    assert m.scatter(MH) == 0.05                            # used as it is
    sl = HODModel(z=7.0, sigma_UV=0.8, dsigma_UV_dlogMh=-0.5, sigma_min=0.0)
    assert sl.scatter(MH)[-1] < 1e-6                        # tends to 0


def test_floor_settable_and_routed():
    m = HODModel(z=7.0, sigma_UV=0.05, sigma_min=0.5)
    assert m.scatter(1e10) == pytest.approx(0.5, abs=1e-3)
    m.update_parameters(sigma_min=0.2)
    assert m.scatter(1e10) == pytest.approx(0.2 + W * np.log1p(np.exp(-3.0)))
    obs = Observables(HODModel(z=7.0))
    obs.luminosity_function(np.array([-20.0]), sigma_min=0.0, sigma_UV=0.05)
    assert obs.hod_model.scatter(1e10) == 0.05   # routed by Observables
    assert "sigma_min" in HODModel.param_names()
    assert MstarHODModel(z=6.0, sigma_Mstar=0.01).scatter(1e11) == \
        pytest.approx(0.3, abs=1e-3)
    with pytest.raises(ValueError):
        HODModel(z=7.0, sigma_min=-0.1)


def test_floor_raises_lf_where_scatter_was_small():
    muv = np.linspace(-23, -18, 6)
    without = Observables(HODModel(z=7.0, sigma_UV=0.05, sigma_min=0.0))
    floored = Observables(HODModel(z=7.0, sigma_UV=0.05))
    lf0 = without.luminosity_function(muv)
    lf1 = floored.luminosity_function(muv)
    assert np.all(np.isfinite(lf1))
    assert lf1[0] > lf0[0]   # more up-scatter at the bright end
