"""Tests for the halo-mass-dependent scatter of the central occupation,

    L(Mh) = sigma + dsigma_dlogMh * (log10 Mh - SIGMA_LOGMH_PIVOT),
    sigma(Mh) = w ln(1 + exp(L / w)),   w = SIGMA_SOFTPLUS_WIDTH,

and its redshift dependence through the inference parametrization.

These test the law without a floor (``sigma_min = 0``, the behaviour before
the default floor ``config.SIGMA_MIN`` = 0.3): the fixture below sets it for
every model built here. The floor is tested in test_scatter_floor.py.
"""

import numpy as np
import pytest

from halogal import HODModel
from halogal.config import (DEFAULT_REDSHIFT_EVOLUTION, SIGMA_LOGMH_PIVOT,
                            SIGMA_SOFTPLUS_WIDTH)
from halogal.inference import ModelParametrization, Parameter, ParameterSet
from halogal.inference.parametrization import (
    HOD_PARAM_SPEC, MODEL_PARAM_NAMES, default_fixed_z_values)
from halogal.model import MstarHODModel, Observables, UVHODModel_FFB

MH = np.logspace(9, 13, 50)
MUV = np.linspace(-22, -17, 6)
PIVOT = 10.0**SIGMA_LOGMH_PIVOT
W = SIGMA_SOFTPLUS_WIDTH


@pytest.fixture(autouse=True)
def no_scatter_floor(monkeypatch):
    """Models built in this module default to no scatter floor."""
    monkeypatch.setattr("halogal.config.SIGMA_MIN", 0.0)


def softplus(line):
    return W * np.log1p(np.exp(np.asarray(line) / W))


def slope_model(z=6.0, sigma_UV=0.69, slope=0.0, **kwargs):
    return HODModel(z=z, sigma_UV=sigma_UV, dsigma_UV_dlogMh=slope, **kwargs)


class TestBackwardCompatibility:
    def test_default_slope_is_zero_and_scatter_constant(self):
        model = HODModel(z=6.0, sigma_UV=0.69)
        assert model.dsigma_UV_dlogMh == 0.0
        assert model.scatter(MH) == 0.69     # scalar, as before

    def test_zero_slope_matches_constant(self):
        ref = HODModel(z=6.0, sigma_UV=0.69)
        np.testing.assert_array_equal(slope_model().Ngal(MH, -19.0),
                                      ref.Ngal(MH, -19.0))
        np.testing.assert_array_equal(
            Observables(slope_model()).luminosity_function(MUV),
            Observables(ref).luminosity_function(MUV))

    def test_repr_unchanged_without_slope(self):
        assert "dsigma_UV_dlogMh" not in repr(HODModel(z=6.0))
        assert "dsigma_UV_dlogMh" not in str(HODModel(z=6.0))


class TestMassDependence:
    def test_linear_in_log_mass_about_pivot(self):
        # far above zero (line >> w) the softplus is the line itself
        model = slope_model(slope=-0.1)
        sig = model.scatter(MH)
        assert sig.shape == MH.shape
        line = 0.69 - 0.1 * (np.log10(MH) - SIGMA_LOGMH_PIVOT)
        np.testing.assert_allclose(sig, softplus(line))
        np.testing.assert_allclose(sig, line, atol=1e-4)
        np.testing.assert_allclose(model.scatter(PIVOT), 0.69, atol=1e-6)

    def test_mass_dependence_changes_lf(self):
        phi0 = Observables(slope_model()).luminosity_function(MUV)
        phi1 = Observables(slope_model(slope=-0.2)).luminosity_function(MUV)
        assert np.all(np.isfinite(phi1))
        assert not np.allclose(phi0, phi1)

    def test_less_scatter_at_high_mass_steepens_bright_end(self):
        # Scatter up-scatters faint haloes into bright bins; less scatter in
        # massive haloes means fewer very bright galaxies.
        phi0 = Observables(slope_model()).luminosity_function(-23.0)
        phi1 = Observables(slope_model(slope=-0.3)).luminosity_function(-23.0)
        assert phi1[0] < phi0[0]

    def test_asymptotes_to_zero(self):
        # the line crosses zero 0.1 dex above the pivot; beyond it the scatter
        # stays positive and decays smoothly towards 0, with no floor
        model = slope_model(sigma_UV=0.1, slope=-1.0)
        mh = np.logspace(9, 15, 200)
        sig = model.scatter(mh)
        assert np.all(sig > 0)
        assert np.all(np.diff(sig) < 0)              # monotonic, no kink
        assert sig[-1] < 1e-30                        # -> 0
        line = 0.1 - 1.0 * (np.log10(mh) - SIGMA_LOGMH_PIVOT)
        np.testing.assert_allclose(sig, softplus(line), rtol=1e-12)
        np.testing.assert_allclose(model.scatter(PIVOT * 10**0.1), W * np.log(2))
        assert np.all(np.isfinite(model.Ncen(mh, -19.0)))

    def test_no_underflow_to_zero(self):
        model = slope_model(sigma_UV=0.1, slope=-20.0)
        sig = model.scatter(np.logspace(9, 15, 50))
        assert np.all(sig > 0)
        assert np.all(np.isfinite(model.Ncen(np.logspace(9, 15, 50), -19.0)))

    def test_scalar_mass(self):
        assert np.ndim(slope_model(slope=0.2).scatter(1e12)) == 0

    def test_mstar_model_and_ffb(self):
        m = MstarHODModel(z=6.0, sigma_Mstar=0.3, dsigma_Mstar_dlogMh=0.1)
        np.testing.assert_allclose(m.scatter(PIVOT * 10), 0.4, atol=1e-4)
        assert "dsigma_Mstar_dlogMh" in MstarHODModel.param_names()
        ffb = UVHODModel_FFB(z=10.0, dsigma_UV_dlogMh=-0.2)
        np.testing.assert_allclose(ffb.scatter(PIVOT * 10),
                                   softplus(ffb.sigma_UV - 0.2))


class TestParameterUpdates:
    def test_update_parameters(self):
        model = slope_model()
        model.update_parameters(dsigma_UV_dlogMh=-0.3, eps0=0.2)
        assert model.dsigma_UV_dlogMh == -0.3
        assert model.eps0 == 0.2

    def test_observables_routing(self):
        obs = Observables(slope_model())
        phi = obs.luminosity_function(MUV, dsigma_UV_dlogMh=-0.15)
        assert obs.hod_model.dsigma_UV_dlogMh == -0.15
        np.testing.assert_allclose(
            phi, Observables(slope_model(slope=-0.15)).luminosity_function(MUV))

    def test_param_names(self):
        assert "dsigma_UV_dlogMh" in HODModel.param_names()
        names = HODModel.param_names()
        assert len(names) == len(set(names))

    def test_repr_str_with_slope(self):
        model = slope_model(slope=-0.1)
        assert "dsigma_UV_dlogMh=-0.1" in repr(model)
        assert "dsigma_UV_dlogMh = -0.1" in str(model)


class TestInference:
    def test_spec_and_defaults(self):
        assert "dsigma_UV_dlogMh" in MODEL_PARAM_NAMES
        assert default_fixed_z_values()["dsigma_UV_dlogMh"] == 0.0
        for _, _, _, slope, offset in HOD_PARAM_SPEC:
            assert slope in DEFAULT_REDSHIFT_EVOLUTION
            assert offset in DEFAULT_REDSHIFT_EVOLUTION

    @pytest.mark.parametrize("mode", ["fixed_z", "evolution", "powerlaw"])
    def test_slope_defaults_to_zero(self, mode):
        out = ModelParametrization(mode).params_for_redshift({}, 7.0)
        assert out["dsigma_UV_dlogMh"] == 0.0

    def test_fixed_z_slope(self):
        ps = ParameterSet([Parameter("sigma_UV", value=0.5, fixed=True),
                           Parameter("dsigma_UV_dlogMh", value=-0.2,
                                     fixed=True)])
        mp = ModelParametrization("fixed_z", ps)
        out = mp.params_for_redshift(ps.to_dict([]), 7.0)
        assert out["sigma_UV"] == 0.5 and out["dsigma_UV_dlogMh"] == -0.2

    def test_powerlaw_redshift_dependence(self):
        # sigma(Mh, z) = sigma_0 x^s1 + slope_0 x^k1 log10(Mh / pivot),
        # x = (1 + z) / (1 + z_p)
        named = {"sigma_UV_0": 0.6, "sigma_UV_1": -1.0,
                 "dsigma_UV_dlogMh_0": -0.1, "dsigma_UV_dlogMh_1": 2.0}
        mp = ModelParametrization("powerlaw", z_pivot=7.0)
        for z in (7.0, 9.0, 11.0):
            out = mp.params_for_redshift(named, z)
            x = (1 + z) / 8.0
            assert out["sigma_UV"] == pytest.approx(0.6 / x)
            assert out["dsigma_UV_dlogMh"] == pytest.approx(-0.1 * x**2)
            model = HODModel(z=z, **out)
            assert model.scatter(PIVOT * 10) == pytest.approx(
                softplus(0.6 / x - 0.1 * x**2))

    def test_linear_evolution_of_slope(self):
        named = {**DEFAULT_REDSHIFT_EVOLUTION,
                 "d_dsigmaUV_dlogMh_dz": -0.05, "C_dsigmaUV_dlogMh": 0.1}
        out = ModelParametrization("evolution").params_for_redshift(named, 8.0)
        assert out["dsigma_UV_dlogMh"] == pytest.approx(0.1 - 0.4)

    def test_negative_slope_is_physical(self):
        out = ModelParametrization("fixed_z").params_for_redshift(
            {"dsigma_UV_dlogMh": -1.5}, 7.0)
        assert ModelParametrization.is_physical(out)


class TestSigmaAnchors:
    """sigma_UV given at two halo masses (sigma_anchors=True)."""

    def test_line_through_anchors(self):
        from halogal.config import SIGMA_ANCHOR_LOGMH
        from halogal.inference.parametrization import sigma_line_at
        mp = ModelParametrization("fixed_z", sigma_anchors=True)
        out = mp.params_for_redshift(
            {"sigma_UV_Mlo": 1.0, "sigma_UV_Mhi": 0.4}, 7.0)
        assert "sigma_UV_Mlo" not in out and "sigma_UV_Mhi" not in out
        assert set(out) == set(MODEL_PARAM_NAMES)
        m_lo, m_hi = SIGMA_ANCHOR_LOGMH
        assert out["dsigma_UV_dlogMh"] == pytest.approx(-0.6 / (m_hi - m_lo))
        assert sigma_line_at(out, m_lo) == pytest.approx(1.0)
        assert sigma_line_at(out, m_hi) == pytest.approx(0.4)
        model = HODModel(z=7.0, **out)
        assert model.scatter(10**m_lo) == pytest.approx(1.0, abs=1e-6)
        assert model.scatter(10**m_hi) == pytest.approx(0.4, abs=1e-4)

    def test_equal_anchors_is_constant_scatter(self):
        mp = ModelParametrization("fixed_z", sigma_anchors=True)
        out = mp.params_for_redshift(
            {"sigma_UV_Mlo": 0.6, "sigma_UV_Mhi": 0.6}, 7.0)
        assert out["dsigma_UV_dlogMh"] == 0.0
        assert out["sigma_UV"] == pytest.approx(0.6)

    def test_defaults_reproduce_constant_model(self):
        for mode in ("fixed_z", "evolution"):
            a = ModelParametrization(mode).params_for_redshift({}, 7.0)
            b = ModelParametrization(mode, sigma_anchors=True) \
                .params_for_redshift({}, 7.0)
            assert a == pytest.approx(b)

    def test_powerlaw_anchors_evolve_separately(self):
        from halogal.inference.parametrization import sigma_line_at
        from halogal.config import SIGMA_ANCHOR_LOGMH
        mp = ModelParametrization("powerlaw", z_pivot=7.0, sigma_anchors=True)
        named = {"sigma_UV_Mlo_0": 1.0, "sigma_UV_Mlo_1": 0.0,
                 "sigma_UV_Mhi_0": 0.4, "sigma_UV_Mhi_1": -2.0}
        out = mp.params_for_redshift(named, 9.0)
        assert sigma_line_at(out, SIGMA_ANCHOR_LOGMH[0]) == pytest.approx(1.0)
        assert sigma_line_at(out, SIGMA_ANCHOR_LOGMH[1]) == pytest.approx(
            0.4 * 1.25**-2)

    def test_non_positive_anchor_rejected(self):
        mp = ModelParametrization("fixed_z", sigma_anchors=True)
        out = mp.params_for_redshift(
            {"sigma_UV_Mlo": -0.1, "sigma_UV_Mhi": 0.4}, 7.0)
        assert not ModelParametrization.is_physical(out)

    def test_names_of_the_other_form_rejected(self):
        from halogal.inference import Uniform
        with pytest.raises(ValueError, match="sigma_anchors=True"):
            ModelParametrization("fixed_z", ParameterSet(
                [Parameter("sigma_UV_Mlo", Uniform(0, 1))]))
        with pytest.raises(ValueError, match="sigma_UV_Mlo and sigma_UV_Mhi"):
            ModelParametrization("powerlaw", ParameterSet(
                [Parameter("sigma_UV_0", Uniform(0, 1))]),
                sigma_anchors=True)

    def test_shared_exponent_scales_whole_line(self):
        from halogal.config import SIGMA_ANCHOR_LOGMH
        from halogal.inference import Uniform
        from halogal.inference.parametrization import sigma_line_at
        names = ("sigma_UV_Mlo_0", "sigma_UV_Mhi_0", "sigma_UV_1")
        ps = ParameterSet([Parameter(n, Uniform(-10, 10)) for n in names])
        mp = ModelParametrization("powerlaw", ps, z_pivot=7.0,
                                  sigma_anchors=True)
        named = {"sigma_UV_Mlo_0": 1.0, "sigma_UV_Mhi_0": 0.4,
                 "sigma_UV_1": -1.5}
        ref = mp.params_for_redshift(named, 7.0)
        for z in (8.0, 10.0, 12.0):
            out = mp.params_for_redshift(named, z)
            factor = ((1 + z) / 8.0) ** -1.5
            for logm in (*SIGMA_ANCHOR_LOGMH, 10.0, 12.0):
                assert sigma_line_at(out, logm) == pytest.approx(
                    factor * sigma_line_at(ref, logm))

    def test_shared_and_own_exponent_rejected(self):
        from halogal.inference import Uniform
        names = ("sigma_UV_Mlo_0", "sigma_UV_Mlo_1", "sigma_UV_1")
        with pytest.raises(ValueError, match="give one"):
            ModelParametrization("powerlaw", ParameterSet(
                [Parameter(n, Uniform(-1, 1)) for n in names]),
                sigma_anchors=True)
