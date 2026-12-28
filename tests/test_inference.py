"""Tests for the halogal.inference subpackage.

Fast, deterministic checks of the parameter/prior/likelihood machinery, plus
slower end-to-end sampler checks (marked ``slow``). The forward model itself
(colossus/halomod) is exercised only where needed; the clustering interpolation
logic is additionally tested with a lightweight stub so it does not depend on a
working halomod/camb stack.
"""

import numpy as np
import pytest

from halogal.inference import (
    Parameter,
    ParameterSet,
    Uniform,
    Normal,
    LogUniform,
    ModelParametrization,
    Dataset,
    GaussianLikelihood,
    EmceeSampler,
    DynestySampler,
)
from halogal.inference.parametrization import MODEL_PARAM_NAMES


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _make_uvlf_data(z=5.4, seed=0, frac_err=0.10, n=12):
    """Forward-generate a noisy UVLF from known parameters."""
    from halogal.model import HODModel, Observables

    rng = np.random.default_rng(seed)
    MUV = np.linspace(-22, -17, n)
    obs = Observables(HODModel(z=z))
    truth = dict(eps0=0.19, logMc=11.64)
    mp = ModelParametrization("fixed_z")
    template = Dataset.uvlf(z=z, MUV=MUV, phi=np.ones(n), sigma=np.ones(n))
    phi = template.predict(obs, mp.params_for_redshift(truth, z))
    sigma = frac_err * phi + 1e-6
    phi_obs = phi + sigma * rng.standard_normal(n)
    return MUV, phi_obs, sigma, truth


class _FakeCorrObservables:
    """Stub mimicking Observables.update_correlation_model (no halomod)."""

    def __init__(self, theta_arcsec, w):
        self._sep = np.asarray(theta_arcsec, float)
        self._w = np.asarray(w, float)
        self.received = None

    def update_correlation_model(self, **kwargs):
        self.received = kwargs
        return {"separation": self._sep, "correlation": self._w,
                "type": "angular"}


# --------------------------------------------------------------------------
# Priors
# --------------------------------------------------------------------------
class TestPriors:
    def test_uniform_unit_transform(self):
        u = Uniform(2.0, 6.0)
        assert u.unit_transform(0.0) == pytest.approx(2.0)
        assert u.unit_transform(0.5) == pytest.approx(4.0)
        assert u.unit_transform(1.0) == pytest.approx(6.0)

    def test_uniform_logpdf_support(self):
        u = Uniform(0.0, 2.0)
        assert np.isfinite(u.logpdf(1.0))
        assert u.logpdf(-0.1) == -np.inf
        assert u.logpdf(2.1) == -np.inf

    def test_normal_unit_transform_and_logpdf(self):
        n = Normal(1.0, 2.0)
        assert n.unit_transform(0.5) == pytest.approx(1.0)
        # symmetric quantiles around the mean
        lo = n.unit_transform(0.1586553)
        hi = n.unit_transform(0.8413447)
        assert lo == pytest.approx(1.0 - 2.0, abs=1e-3)
        assert hi == pytest.approx(1.0 + 2.0, abs=1e-3)
        # logpdf maximised at the mean
        assert n.logpdf(1.0) > n.logpdf(3.0)

    def test_loguniform(self):
        lu = LogUniform(1e9, 1e13)
        assert np.log10(lu.unit_transform(0.5)) == pytest.approx(11.0)
        assert lu.logpdf(1e8) == -np.inf
        assert np.isfinite(lu.logpdf(1e11))


# --------------------------------------------------------------------------
# ParameterSet
# --------------------------------------------------------------------------
class TestParameterSet:
    def test_roundtrip_and_fixed(self):
        ps = ParameterSet([
            Parameter("eps0", Uniform(0.0, 1.0)),
            Parameter("logMc", Normal(11.6, 0.5)),
            Parameter("a", value=0.69, fixed=True),
        ])
        assert ps.ndim == 2
        assert ps.names == ["eps0", "logMc"]
        d = ps.to_dict([0.2, 11.7])
        assert d == {"a": 0.69, "eps0": 0.2, "logMc": 11.7}
        # fixed parameter never enters theta
        assert "a" not in ps.names

    def test_log_prior_out_of_bounds(self):
        ps = ParameterSet([Parameter("eps0", Uniform(0.0, 1.0))])
        assert np.isfinite(ps.log_prior([0.5]))
        assert ps.log_prior([1.5]) == -np.inf

    def test_unit_transform_and_initial(self):
        ps = ParameterSet([
            Parameter("eps0", Uniform(0.0, 1.0)),
            Parameter("logMc", Uniform(11.0, 12.0)),
        ])
        theta = ps.unit_transform([0.5, 0.5])
        assert theta == pytest.approx([0.5, 11.5])
        pos = ps.initial(20, rng=np.random.default_rng(0))
        assert pos.shape == (20, 2)
        # every walker must start with finite prior
        assert all(np.isfinite(ps.log_prior(p)) for p in pos)

    def test_fixed_requires_value(self):
        with pytest.raises(ValueError):
            Parameter("a", fixed=True)

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            ParameterSet([
                Parameter("eps0", Uniform(0, 1)),
                Parameter("eps0", Uniform(0, 1)),
            ])


# --------------------------------------------------------------------------
# ModelParametrization
# --------------------------------------------------------------------------
class TestParametrization:
    def test_fixed_z_log_to_linear_mass(self):
        ps = ParameterSet([Parameter("logMc", Uniform(11.0, 12.0))])
        mp = ModelParametrization("fixed_z", ps)
        out = mp.params_for_redshift(ps.to_dict([11.7]), z=5.4)
        assert out["Mc"] == pytest.approx(10 ** 11.7)
        # unspecified params filled from config defaults
        assert out["a"] == pytest.approx(0.69)
        assert np.log10(out["Mcut"]) == pytest.approx(9.57)

    def test_evolution_recovers_config_defaults(self):
        # All coefficients fixed at published defaults -> reproduce z=5.4 fit.
        mp = ModelParametrization("evolution")
        out = mp.params_for_redshift({}, z=5.4)
        assert out["eps0"] == pytest.approx(0.198, abs=1e-3)
        assert np.log10(out["Mc"]) == pytest.approx(11.616, abs=1e-3)
        assert out["b"] == pytest.approx(0.646, abs=1e-3)

    def test_powerlaw_pivot_and_exponent(self):
        # A(z) = A_0 ((1+z)/(1+z_pivot))^A_1; masses: log10 M likewise.
        ps = ParameterSet([
            Parameter("eps0_0", Uniform(0, 1)), Parameter("eps0_1", Uniform(-5, 5)),
            Parameter("logMc_0", Uniform(10, 13)),
            Parameter("logMc_1", Uniform(-5, 5))])
        mp = ModelParametrization("powerlaw", ps, z_pivot=7.0)
        named = ps.to_dict([0.1, -2.0, 11.5, 1.5])
        at_pivot = mp.params_for_redshift(named, 7.0)
        assert at_pivot["eps0"] == pytest.approx(0.1)
        assert np.log10(at_pivot["Mc"]) == pytest.approx(11.5)
        out = mp.params_for_redshift(named, 11.0)
        assert out["eps0"] == pytest.approx(0.1 * 1.5 ** -2.0)
        assert out["Mc"] == pytest.approx(10 ** 11.5 * 1.5 ** 1.5)

    def test_powerlaw_falls_back_to_linear(self):
        # Parameters without power-law coefficients follow the linear law:
        # the published evolution, or given (slope, offset) coefficients.
        ps = ParameterSet([
            Parameter("eps0_0", Uniform(0, 1)), Parameter("eps0_1", Uniform(-5, 5)),
            Parameter("d_a_dz", fixed=True, value=0.0),
            Parameter("C_a", fixed=True, value=0.8)])
        mp = ModelParametrization("powerlaw", ps, z_pivot=7.0)
        out = mp.params_for_redshift(ps.to_dict([0.1, 0.0]), 9.0)
        lin = ModelParametrization("evolution").params_for_redshift({}, 9.0)
        assert out["a"] == pytest.approx(0.8)
        assert out["b"] == pytest.approx(lin["b"])
        assert out["Mc"] == pytest.approx(lin["Mc"])

    def test_powerlaw_own_pivot(self):
        # logMc_0 fixed at its own pivot z = 7, logMc_1 free, while the
        # other parameters stay normalised at z_pivot = 2
        ps = ParameterSet([
            Parameter("eps0_0", Uniform(0, 1)), Parameter("eps0_1", Uniform(-5, 5)),
            Parameter("logMc_0", fixed=True, value=11.8),
            Parameter("logMc_1", Uniform(-10, 10))])
        mp = ModelParametrization("powerlaw", ps, z_pivot=2.0,
                                  pivots={"logMc": 7.0})
        assert mp.pivot_of("logMc") == 7.0 and mp.pivot_of("eps0") == 2.0
        named = ps.to_dict([0.2, 1.0, 1.5])
        assert np.log10(mp.params_for_redshift(named, 7.0)["Mc"]) == \
            pytest.approx(11.8)
        assert np.log10(mp.params_for_redshift(named, 12.5)["Mc"]) == \
            pytest.approx(11.8 + 1.5 * np.log10(13.5 / 8.0))
        assert mp.params_for_redshift(named, 2.0)["eps0"] == pytest.approx(0.2)
        with pytest.raises(ValueError, match="unknown"):
            ModelParametrization("powerlaw", pivots={"Mc": 7.0})
        with pytest.raises(ValueError, match="powerlaw"):
            ModelParametrization("fixed_z", pivots={"logMc": 7.0})

    @staticmethod
    def _vcirc(a_params, **kwargs):
        ps = ParameterSet([
            Parameter("eps0_0", Uniform(0, 1)),
            Parameter("eps0_1", Uniform(-10, 10)),
            Parameter("logMc_0", fixed=True, value=11.8), *a_params])
        return ps, ModelParametrization(
            "powerlaw", ps, z_pivot=2.0, z_lo=2.0, z_hi=12.5,
            pivots={"logMc": 7.0}, knee_vcirc=True, **kwargs)

    def test_knee_vcirc_constant_a(self):
        # Mc(z) = Mc(7) [(1+z)/8]^(eps0_1 / a - 3/2)
        ps, mp = self._vcirc([Parameter("a_0", Uniform(0.01, 1.5)),
                              Parameter("a_1", fixed=True, value=0.0)])
        for eps_1, a in ((1.2, 0.6), (0.0, 0.8), (-0.5, 0.4)):
            named = ps.to_dict([0.2, eps_1, a])
            gamma = eps_1 / a - 1.5
            for z in (2.0, 7.0, 12.5):
                assert mp.knee_exponent(named, z) == pytest.approx(gamma)
                assert np.log10(mp.params_for_redshift(named, z)["Mc"]) == \
                    pytest.approx(11.8 + gamma * np.log10((1 + z) / 8.0))

    @pytest.mark.parametrize("a_hi", [0.6, 1.1])
    def test_knee_vcirc_low_mass_sfe_depends_on_vc_only(self, a_hi):
        # the point of the relation: far below the knee, haloes of equal
        # v_c ~ Mh^(1/3) (1+z)^(1/2) have eps = 2 eps0(7) (v_c/v_0)^(3 a(z)),
        # v_0 that of the knee at z = 7; the same at every z for constant a
        from halogal.model import UVHMRModel
        ps, mp = self._vcirc([Parameter("a_zlo", Uniform(0.01, 1.5)),
                              Parameter("a_zhi", Uniform(0.01, 1.5))])
        named = ps.to_dict([0.2, 0.9, 0.6, a_hi])
        eps0_7 = mp.params_for_redshift(named, 7.0)["eps0"]
        x = 1e-2   # v_c / v_0
        for z in (2.0, 7.0, 12.5):
            p = mp.params_for_redshift(named, z)
            Mh = 10 ** 11.8 * x ** 3 * ((1 + z) / 8.0) ** -1.5
            eps = UVHMRModel(z=z, eps0=p["eps0"], Mc=p["Mc"], a=p["a"],
                             b=p["b"]).star_formation_efficiency(Mh)
            assert eps == pytest.approx(2 * eps0_7 * x ** (3 * p["a"]),
                                        rel=1e-3)

    def test_knee_vcirc_rejects_bad_input(self):
        a = [Parameter("a_0", Uniform(-1, 1.5)),
             Parameter("a_1", fixed=True, value=0.0)]
        ps, mp = self._vcirc(a)
        assert not mp.is_physical(
            mp.params_for_redshift(ps.to_dict([0.2, 1.0, -0.1]), 9.0))
        assert not mp.is_physical(   # overflowing Mc
            mp.params_for_redshift(ps.to_dict([0.2, 10.0, 1e-3]), 12.5))
        with pytest.raises(ValueError, match="logMc_0 only"):
            self._vcirc([*a, Parameter("logMc_1", Uniform(-1, 1))])
        with pytest.raises(ValueError, match="needs the power-law form"):
            ModelParametrization("powerlaw", ParameterSet([
                Parameter("logMc_0", Uniform(10, 13))]), knee_vcirc=True)
        with pytest.raises(ValueError, match="powerlaw"):
            ModelParametrization("fixed_z", knee_vcirc=True)
        # without Mc coefficients: the linear (published) law, as before
        lin = ModelParametrization("evolution").params_for_redshift({}, 9.0)
        assert ModelParametrization("powerlaw", knee_vcirc=True)\
            .params_for_redshift({}, 9.0)["Mc"] == pytest.approx(lin["Mc"])

    def test_sigma_vcirc_depends_on_vc_only(self):
        # sigma_UV_0 at 10^10.5 Msun and its own pivot z = 7; the same scatter
        # at every z for haloes of equal v_c ~ Mh^(1/3) (1+z)^(1/2)
        from halogal.inference.parametrization import sigma_line_at
        ps = ParameterSet([
            Parameter("sigma_UV_0", Uniform(0.3, 10)),
            Parameter("dsigma_UV_dlogvc", Uniform(-6, 6))])
        mp = ModelParametrization("powerlaw", ps, z_pivot=2.0,
                                  pivots={"sigma_UV": 7.0}, sigma_vcirc=True)
        named = ps.to_dict([0.9, -2.1])
        # 1 dex of v_c is 3 dex of halo mass or 2 dex of 1 + z
        assert sigma_line_at(mp.params_for_redshift(named, 7.0), 13.5) \
            == pytest.approx(0.9 - 2.1)
        assert sigma_line_at(mp.params_for_redshift(named, 799.0), 10.5) \
            == pytest.approx(0.9 - 2.1)
        at7 = mp.params_for_redshift(named, 7.0)
        assert at7["sigma_UV"] == pytest.approx(0.9)
        for z in (2.0, 12.5):
            p = mp.params_for_redshift(named, z)
            shift = 1.5 * np.log10((1 + z) / 8.0)
            assert p["sigma_UV"] == pytest.approx(0.9 - 0.7 * shift)
            for logm in (9.5, 11.5):   # equal v_c: lower mass at higher z
                assert sigma_line_at(p, logm - shift) == pytest.approx(
                    sigma_line_at(at7, logm))
        # without its two parameters: the linear law (published values)
        assert ModelParametrization("powerlaw", sigma_vcirc=True)\
            .params_for_redshift({}, 9.0) == ModelParametrization("powerlaw")\
            .params_for_redshift({}, 9.0)
        for extra in ("sigma_UV_1", "sigma_UV_d1pz", "dsigma_UV_dlogMh_0"):
            with pytest.raises(ValueError, match="dsigma_UV_dlogvc only"):
                ModelParametrization("powerlaw", ParameterSet(
                    ps.parameters + [Parameter(extra, Uniform(-1, 1))]),
                    sigma_vcirc=True)
        with pytest.raises(ValueError, match="dsigma_UV_dlogvc only"):
            ModelParametrization("powerlaw", ParameterSet(
                [Parameter("sigma_UV_0", Uniform(0, 1))]), sigma_vcirc=True)
        with pytest.raises(ValueError, match="dsigma_UV_dlogvc"):
            ModelParametrization("powerlaw", ps)   # needs sigma_vcirc
        for kw in (dict(mode="fixed_z"),
                   dict(mode="powerlaw", sigma_anchors=True)):
            with pytest.raises(ValueError, match="sigma_vcirc only"):
                ModelParametrization(sigma_vcirc=True, **kw)

    def test_sigma_linear_in_log1pz(self):
        # sigma_UV_0 + s_M log10(Mh / 10^10.5) + s_z log10((1+z) / 8)
        from halogal.inference.parametrization import sigma_line_at
        pars = [Parameter("sigma_UV_0", Uniform(0.3, 10)),
                Parameter("dsigma_UV_dlog1pz", Uniform(-10, 10)),
                Parameter("dsigma_UV_dlogMh_0", Uniform(-2, 2)),
                Parameter("dsigma_UV_dlogMh_1", fixed=True, value=0.0)]
        kw = dict(z_pivot=2.0, pivots={"sigma_UV": 7.0})
        ps = ParameterSet(pars)
        mp = ModelParametrization("powerlaw", ps, **kw)
        for z in (2.0, 7.0, 12.5):
            for s_z in (3.0, -1.05):
                p = mp.params_for_redshift(ps.to_dict([0.9, s_z, -0.7]), z)
                for m in (9.0, 10.5, 12.0):
                    assert sigma_line_at(p, m) == pytest.approx(
                        0.9 - 0.7 * (m - 10.5) + s_z * np.log10((1 + z) / 8))
        # slope 3/2 of the mass slope: the scatter set by v_c alone
        vc = ParameterSet([pars[0], Parameter("dsigma_UV_dlogvc",
                                              Uniform(-6, 6))])
        vc_mp = ModelParametrization("powerlaw", vc, sigma_vcirc=True, **kw)
        for z in (2.0, 12.5):
            assert mp.params_for_redshift(
                ps.to_dict([0.9, -1.05, -0.7]), z)["sigma_UV"] == \
                pytest.approx(vc_mp.params_for_redshift(
                    vc.to_dict([0.9, -2.1]), z)["sigma_UV"])
        for bad in (pars[1:], pars + [Parameter("sigma_UV_1",
                                                Uniform(-1, 1))]):
            with pytest.raises(ValueError, match="dsigma_UV_dlog1pz needs"):
                ModelParametrization("powerlaw", ParameterSet(bad), **kw)

    def test_linear_in_z_form(self):
        # sigma_UV(10^10, z) = sigma_UV_0 + sigma_UV_d1pz [(1+z)/(1+z_p) - 1],
        # with the mass slope constant in z (exponent fixed at 0)
        ps = ParameterSet([
            Parameter("sigma_UV_0", Uniform(0.3, 10)),
            Parameter("sigma_UV_d1pz", Uniform(-1, 1)),
            Parameter("dsigma_UV_dlogMh_0", Uniform(-2, 2)),
            Parameter("dsigma_UV_dlogMh_1", fixed=True, value=0.0)])
        mp = ModelParametrization("powerlaw", ps, z_pivot=7.0)
        named = ps.to_dict([0.8, -0.05, -0.3])
        for z in (7.0, 9.0, 12.5):
            out = mp.params_for_redshift(named, z)
            assert out["sigma_UV"] == pytest.approx(
                0.8 - 0.05 * ((1 + z) / 8.0 - 1))
            assert out["dsigma_UV_dlogMh"] == pytest.approx(-0.3)
        with pytest.raises(ValueError, match="give one"):
            ModelParametrization("powerlaw", ParameterSet([
                Parameter("sigma_UV_0", Uniform(0, 1)),
                Parameter("sigma_UV_1", Uniform(-5, 5)),
                Parameter("sigma_UV_d1pz", Uniform(-1, 1))]))
        with pytest.raises(ValueError, match="needs both"):
            ModelParametrization("powerlaw", ParameterSet([
                Parameter("sigma_UV_d1pz", Uniform(-1, 1))]))

    def test_linear_in_z_log10_eps0_and_masses(self):
        # log10 eps0(z) = log10 eps0_0 + eps0_d1pz [(1+z)/(1+z_p) - 1];
        # log10 Mc likewise (logMc_0 fixed, at its own pivot z = 7); b linear
        # in its value
        ps = ParameterSet([
            Parameter("eps0_0", Uniform(1e-6, 100)),
            Parameter("eps0_d1pz", Uniform(-1, 1)),
            Parameter("logMc_0", fixed=True, value=11.8),
            Parameter("logMc_d1pz", Uniform(-1, 1)),
            Parameter("b_0", Uniform(0.01, 1.14)),
            Parameter("b_d1pz", Uniform(-1, 1))])
        mp = ModelParametrization("powerlaw", ps, z_pivot=2.0,
                                  pivots={"logMc": 7.0})
        named = ps.to_dict([0.1, -0.1, 0.05, 0.6, 0.02])
        for z in (7.0, 10.0):
            out = mp.params_for_redshift(named, z)
            x2, x7 = (1 + z) / 3.0 - 1, (1 + z) / 8.0 - 1
            assert np.log10(out["eps0"]) == pytest.approx(-1.0 - 0.1 * x2)
            assert np.log10(out["Mc"]) == pytest.approx(11.8 + 0.05 * x7)
            assert out["b"] == pytest.approx(0.6 + 0.02 * x2)

    def test_is_physical_slopes_and_scatter_floor(self):
        mp = ModelParametrization("powerlaw", ParameterSet([
            Parameter("b_0", Uniform(0.01, 1.14)),
            Parameter("b_d1pz", Uniform(-1, 1))]))
        good = {"eps0": 0.1, "Mc": 1e12, "a": 0.6, "b": 0.4, "sigma_UV": 0.5}
        assert mp.is_physical(good)
        assert not mp.is_physical({**good, "b": -0.1})
        assert not mp.is_physical({**good, "a": 0.0})
        # a sigma_UV line below zero is allowed only with a scatter floor
        assert not mp.is_physical({**good, "sigma_UV": -0.2})
        assert mp.is_physical({**good, "sigma_UV": -0.2}, sigma_floor=0.3)

    def test_powerlaw_needs_both_coefficients(self):
        with pytest.raises(ValueError, match="needs both"):
            ModelParametrization(
                "powerlaw", ParameterSet([Parameter("eps0_0", Uniform(0, 1))]))

    def test_anchored_powerlaw_hits_anchors_and_stays_between(self):
        # A(z) = A_zlo (A_zhi / A_zlo)^t, t = log10((1+z)/(1+z_lo)) /
        # log10((1+z_hi)/(1+z_lo)): exact at the anchors, monotonic between.
        ps = ParameterSet([
            Parameter("b_zlo", Uniform(0, 1.14)),
            Parameter("b_zhi", Uniform(0, 1.14)),
            Parameter("logMc_zlo", Uniform(8, 14)),
            Parameter("logMc_zhi", Uniform(8, 14))])
        mp = ModelParametrization("powerlaw", ps, z_lo=7.0, z_hi=12.5)
        named = ps.to_dict([0.55, 0.22, 11.8, 12.3])
        lo, hi = (mp.params_for_redshift(named, z) for z in (7.0, 12.5))
        assert lo["b"] == pytest.approx(0.55)
        assert hi["b"] == pytest.approx(0.22)
        assert np.log10(lo["Mc"]) == pytest.approx(11.8)
        assert np.log10(hi["Mc"]) == pytest.approx(12.3)
        bs = [mp.params_for_redshift(named, z)["b"]
              for z in np.linspace(7.0, 12.5, 23)]
        assert np.all(np.diff(bs) < 0)
        assert min(bs) >= 0.22 - 1e-12 and max(bs) <= 0.55 + 1e-12
        # the same law as the pivot form, with the derived exponent
        exponent = np.log(0.22 / 0.55) / np.log(13.5 / 8.0)
        assert mp.params_for_redshift(named, 9.0)["b"] == pytest.approx(
            0.55 * (10.0 / 8.0) ** exponent)

    def test_anchored_powerlaw_nonpositive_anchor_rejected(self):
        ps = ParameterSet([Parameter("a_zlo", Uniform(0, 1.5)),
                           Parameter("a_zhi", Uniform(0, 1.5))])
        mp = ModelParametrization("powerlaw", ps, z_lo=7.0, z_hi=12.5)
        out = mp.params_for_redshift(ps.to_dict([0.0, 0.7]), 9.0)
        assert not mp.is_physical(out)

    def test_anchored_powerlaw_validation(self):
        anchors = [Parameter("a_zlo", Uniform(0, 1.5)),
                   Parameter("a_zhi", Uniform(0, 1.5))]
        with pytest.raises(ValueError, match="z_lo"):   # anchors not given
            ModelParametrization("powerlaw", ParameterSet(anchors))
        with pytest.raises(ValueError, match="needs both"):
            ModelParametrization(
                "powerlaw", ParameterSet(anchors[:1]), z_lo=7.0, z_hi=12.5)
        with pytest.raises(ValueError, match="both power-law forms"):
            ModelParametrization(
                "powerlaw",
                ParameterSet(anchors + [Parameter("a_0", Uniform(0, 1.5)),
                                        Parameter("a_1", Uniform(-5, 5))]),
                z_lo=7.0, z_hi=12.5)
        with pytest.raises(ValueError, match="z_lo < z_hi"):
            ModelParametrization("powerlaw", z_lo=12.5, z_hi=7.0)

    def test_ratio_powerlaw_falls_from_zlo(self):
        # A(z) = A_zlo * ratio^t: A(z_hi) = ratio * A_zlo, and a ratio in
        # (0, 1] makes A fall monotonically, staying within (0, A_zlo].
        ps = ParameterSet([Parameter("b_zlo", Uniform(0, 1.14)),
                           Parameter("b_ratio", Uniform(0, 1))])
        mp = ModelParametrization("powerlaw", ps, z_lo=7.0, z_hi=12.5)
        named = ps.to_dict([0.55, 0.4])
        assert mp.params_for_redshift(named, 7.0)["b"] == pytest.approx(0.55)
        assert mp.params_for_redshift(named, 12.5)["b"] == pytest.approx(0.22)
        bs = [mp.params_for_redshift(named, z)["b"]
              for z in np.linspace(7.0, 12.5, 23)]
        assert np.all(np.diff(bs) < 0)
        # identical to the anchored form through the same two values
        anch = ModelParametrization(
            "powerlaw", ParameterSet([Parameter("b_zlo", Uniform(0, 1.14)),
                                      Parameter("b_zhi", Uniform(0, 1.14))]),
            z_lo=7.0, z_hi=12.5)
        assert mp.params_for_redshift(named, 9.3)["b"] == pytest.approx(
            anch.params_for_redshift({"b_zlo": 0.55, "b_zhi": 0.22}, 9.3)["b"])
        # a zero ratio has no power law through it: rejected
        out = mp.params_for_redshift(ps.to_dict([0.55, 0.0]), 9.0)
        assert not mp.is_physical(out)

    def test_ratio_powerlaw_validation(self):
        lo = Parameter("b_zlo", Uniform(0, 1.14))
        ratio = Parameter("b_ratio", Uniform(0, 1))
        with pytest.raises(ValueError, match="needs both"):   # no b_zlo
            ModelParametrization("powerlaw", ParameterSet([ratio]),
                                 z_lo=7.0, z_hi=12.5)
        with pytest.raises(ValueError, match="give one"):
            ModelParametrization(
                "powerlaw",
                ParameterSet([lo, ratio,
                              Parameter("b_zhi", Uniform(0, 1.14))]),
                z_lo=7.0, z_hi=12.5)
        with pytest.raises(ValueError, match="Unrecognised"):   # masses
            ModelParametrization(
                "powerlaw",
                ParameterSet([Parameter("logMc_zlo", Uniform(8, 14)),
                              Parameter("logMc_ratio", Uniform(0, 1))]),
                z_lo=7.0, z_hi=12.5)

    def test_unknown_name_rejected(self):
        with pytest.raises(ValueError):
            ModelParametrization(
                "fixed_z", ParameterSet([Parameter("epsilon", Uniform(0, 1))])
            )

    def test_bad_mode(self):
        with pytest.raises(ValueError):
            ModelParametrization("bogus")


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class TestDataset:
    def test_sigma_builds_diagonal_cov(self):
        phi = np.array([1.0, 2.0, 3.0])
        sig = np.array([0.1, 0.2, 0.3])
        ds = Dataset.uvlf(z=6, MUV=np.array([-20, -19, -18]), phi=phi, sigma=sig)
        assert np.allclose(ds.cov, np.diag(sig ** 2))

    def test_cholesky_chi2_matches_direct(self):
        phi = np.array([1.0, 2.0, 3.0])
        sig = np.array([0.1, 0.2, 0.3])
        model = np.array([1.1, 1.8, 3.0])
        ds = Dataset.uvlf(z=6, MUV=np.array([-20, -19, -18]), phi=phi, sigma=sig)
        r = phi - model
        assert ds.chi2(model) == pytest.approx(np.sum((r / sig) ** 2))
        # full-matrix covariance gives the identical result
        ds2 = Dataset.uvlf(z=6, MUV=np.array([-20, -19, -18]), phi=phi,
                           cov=np.diag(sig ** 2))
        assert ds2.chi2(model) == pytest.approx(ds.chi2(model))

    def test_requires_exactly_one_of_cov_sigma(self):
        with pytest.raises(ValueError):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1, 2])
        with pytest.raises(ValueError):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1, 2],
                         sigma=[0.1, 0.1], cov=np.eye(2))

    def test_split_normal_symmetric_limit(self):
        # sigma_low == sigma_upp reproduces the symmetric Gaussian exactly.
        MUV = np.array([-20, -19, -18])
        phi = np.array([1.0, 2.0, 3.0])
        sig = np.array([0.1, 0.2, 0.3])
        model = np.array([1.1, 1.8, 3.0])
        sym = Dataset.uvlf(z=6, MUV=MUV, phi=phi, sigma=sig)
        asym = Dataset.uvlf(z=6, MUV=MUV, phi=phi, sigma_low=sig, sigma_upp=sig)
        assert asym.is_asymmetric and not sym.is_asymmetric
        assert asym.chi2(model) == pytest.approx(sym.chi2(model))
        assert asym.log_likelihood(model) == pytest.approx(
            sym.log_likelihood(model))

    def test_split_normal_side_selection(self):
        # model below the datum -> sigma_low; model above -> sigma_upp.
        MUV = np.array([-20, -19])
        phi = np.array([1.0, 1.0])
        lo = np.array([0.1, 0.1])
        hi = np.array([0.4, 0.4])
        ds = Dataset.uvlf(z=6, MUV=MUV, phi=phi, sigma_low=lo, sigma_upp=hi)
        model = np.array([0.8, 1.2])  # first below, second above
        assert ds.effective_sigma(model) == pytest.approx([0.1, 0.4])
        expected = (0.2 / 0.1) ** 2 + (0.2 / 0.4) ** 2
        assert ds.chi2(model) == pytest.approx(expected)
        norm = np.sum(np.log(np.sqrt(2.0 / np.pi) / (lo + hi)))
        assert ds.log_likelihood(model) == pytest.approx(norm - 0.5 * expected)

    def test_split_normal_continuous_at_datum(self):
        ds = Dataset.uvlf(z=6, MUV=[-20], phi=[1.0],
                          sigma_low=[0.1], sigma_upp=[0.5])
        eps = 1e-9
        assert ds.log_likelihood([1.0 - eps]) == pytest.approx(
            ds.log_likelihood([1.0 + eps]))

    def test_split_normal_validation(self):
        MUV, phi = [-20, -19], [1, 2]
        with pytest.raises(ValueError, match="together"):
            Dataset.uvlf(z=6, MUV=MUV, phi=phi, sigma_low=[0.1, 0.1])
        with pytest.raises(ValueError, match="exactly one"):
            Dataset.uvlf(z=6, MUV=MUV, phi=phi, sigma=[0.1, 0.1],
                         sigma_low=[0.1, 0.1], sigma_upp=[0.1, 0.1])
        with pytest.raises(ValueError, match="exactly one"):
            Dataset.uvlf(z=6, MUV=MUV, phi=phi, cov=np.eye(2),
                         sigma_low=[0.1, 0.1], sigma_upp=[0.1, 0.1])
        with pytest.raises(ValueError, match="strictly positive"):
            Dataset.uvlf(z=6, MUV=MUV, phi=phi,
                         sigma_low=[0.1, 0.0], sigma_upp=[0.1, 0.1])

    def test_uvlf_bin_width_forwarded(self):
        # dMUV sets the bin over which the model Phi is averaged.
        class _Stub:
            def __init__(self):
                self.calls = []

            def luminosity_function(self, MUV, dMUV=0.05, **params):
                self.calls.append(dMUV)
                return np.full(np.size(MUV), dMUV)

        MUV, phi, sig = [-21.0, -20.5, -20.0], [1.0, 1.0, 1.0], [0.1] * 3
        stub = _Stub()
        ds = Dataset.uvlf(z=7, MUV=MUV, phi=phi, sigma=sig)
        assert ds.predict(stub, {}) == pytest.approx([0.05] * 3)  # default
        ds = Dataset.uvlf(z=7, MUV=MUV, phi=phi, sigma=sig, dMUV=0.5)
        assert ds.predict(stub, {}) == pytest.approx([0.5] * 3)
        ds = Dataset.uvlf(z=7, MUV=MUV, phi=phi, sigma=sig,
                          dMUV=[0.5, 1.0, 0.25])
        assert ds.predict(stub, {}) == pytest.approx([0.5, 1.0, 0.25])
        with pytest.raises(ValueError):
            Dataset.uvlf(z=7, MUV=MUV, phi=phi, sigma=sig, dMUV=[0.5, 0.5])
        with pytest.raises(ValueError):
            Dataset.uvlf(z=7, MUV=MUV, phi=phi, sigma=sig, dMUV=0.0)

    def test_uvlf_bin_average_matches_observables(self):
        from halogal.model import HODModel, Observables
        obs = Observables(HODModel(z=7.0))
        mp = ModelParametrization("fixed_z").params_for_redshift({}, 7.0)
        MUV = np.array([-21.0, -19.0])
        ds = Dataset.uvlf(z=7, MUV=MUV, phi=[1e-5, 1e-4], sigma=[1e-6, 1e-5],
                          dMUV=0.5)
        expected = obs.luminosity_function(MUV, 0.5, **mp)
        assert ds.predict(obs, mp) == pytest.approx(expected)

    def test_clustering_requires_threshold(self):
        with pytest.raises(ValueError):
            Dataset.clustering(z=6, theta=[1, 2], w=[1, 2], sigma=[1, 1])

    def test_clustering_predict_interpolation_with_stub(self):
        # log-theta interpolation of model w onto the data abscissa.
        theta_model = np.logspace(0, 3.5, 50)       # 1 .. ~3000 arcsec
        w_model = 5.0 * (theta_model / 10.0) ** -0.8
        fake = _FakeCorrObservables(theta_model, w_model)
        theta_data = np.array([2.0, 20.0, 200.0])
        ds = Dataset.clustering(z=6, theta=theta_data, w=np.ones(3),
                                sigma=np.ones(3), MUV_thresh1=-19.0)
        model_params = {n: 1.0 for n in MODEL_PARAM_NAMES}
        model_params["junk"] = 999.0  # must be filtered out
        pred = ds.predict(fake, model_params)
        expected = np.interp(np.log10(theta_data), np.log10(theta_model), w_model)
        assert pred == pytest.approx(expected)
        # only recognised correlation params are forwarded
        assert "junk" not in fake.received
        assert set(fake.received) <= set(MODEL_PARAM_NAMES)


# --------------------------------------------------------------------------
# GaussianLikelihood (UVLF only; no halomod needed)
# --------------------------------------------------------------------------
class TestGaussianLikelihoodUVLF:
    def test_likelihood_peaks_near_truth(self):
        MUV, phi, sigma, truth = _make_uvlf_data()
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), catch_errors=False)
        ll_truth = like.log_likelihood({"eps0": 0.19, "logMc": 11.64})
        ll_bad = like.log_likelihood({"eps0": 0.35, "logMc": 11.1})
        assert ll_truth > ll_bad

    def test_too_many_clustering_per_bin_rejected(self):
        d1 = Dataset.clustering(z=6, theta=[1, 2], w=[1, 1], sigma=[1, 1],
                                MUV_thresh1=-19, label="w bright")
        d2 = Dataset.clustering(z=6, theta=[1, 2], w=[1, 1], sigma=[1, 1],
                                MUV_thresh1=-20, label="w faint")
        with pytest.raises(ValueError, match="one clustering dataset"):
            GaussianLikelihood([d1, d2], ModelParametrization("fixed_z"))

    def test_hmf_points_speeds_uvlf_without_changing_result(self):
        # A coarser HMF grid for a clustering-free bin must barely change the
        # (smooth) UVLF likelihood.
        MUV, phi, sigma, _ = _make_uvlf_data()
        ds = Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)
        full = GaussianLikelihood([ds], ModelParametrization("fixed_z"))
        coarse = GaussianLikelihood([ds], ModelParametrization("fixed_z"),
                                    hmf_points=256)
        ll_full = full.log_likelihood({"eps0": 0.19})
        ll_coarse = coarse.log_likelihood({"eps0": 0.19})
        assert abs(ll_coarse - ll_full) < 0.01 * abs(ll_full)
        # the coarse bin actually used the 256-point grid
        coarse._ensure_setup()
        log10m, _ = coarse._bins[5.4]["obs"]._get_hmf()
        assert len(log10m) == 256

    def test_check_returns_finite_per_dataset(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma, label="uvlf")],
            ModelParametrization("fixed_z"))
        out = like.check({"eps0": 0.19})
        assert set(out) == {"uvlf"} and np.isfinite(out["uvlf"])

    def test_setup_error_fails_fast_even_with_catch_errors(self):
        # A clustering dataset with a bogus halomod model makes
        # initialize_correlation_model raise; that is a configuration error and
        # must propagate from log_likelihood even though catch_errors=True
        # (it must NOT be silently masked as -inf).
        pytest.importorskip("halomod")
        theta = np.array([1.0, 10.0, 100.0])
        clu = Dataset.clustering(
            z=5.4, theta=theta, w=np.ones(3), sigma=np.ones(3), MUV_thresh1=-20.0,
            corr_kwargs=dict(correlation_type="angular",
                             exclusion_model="NOT_A_REAL_MODEL"))
        like = GaussianLikelihood([clu], ModelParametrization("fixed_z"),
                                  catch_errors=True)
        with pytest.raises(Exception):
            like.log_likelihood({"eps0": 0.19})

    def test_pickle_drops_live_observables(self):
        import pickle
        MUV, phi, sigma, _ = _make_uvlf_data()
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z"))
        like.log_likelihood({"eps0": 0.19})        # build live bins
        restored = pickle.loads(pickle.dumps(like))
        assert restored._bins is None              # rebuilt lazily per process
        assert np.isfinite(restored.log_likelihood({"eps0": 0.19}))


# --------------------------------------------------------------------------
# Samplers (slow)
# --------------------------------------------------------------------------
class _ToyLikelihood:
    """Cheap Gaussian log-likelihood in eps0 (no forward model)."""

    parametrization = ModelParametrization("fixed_z")

    def _ensure_setup(self):
        pass

    def log_likelihood(self, named):
        return -0.5 * ((named["eps0"] - 0.2) / 0.05) ** 2


class TestEmceeCallback:
    def _sampler(self):
        params = ParameterSet([Parameter("eps0", Uniform(0.01, 0.5))])
        return EmceeSampler(params, _ToyLikelihood())

    def test_callback_every_n_steps_fixed(self):
        seen = []
        self._sampler().run(nwalkers=8, nsteps=250, progress=False, seed=0,
                            callback=lambda s: seen.append(s.iteration),
                            callback_every=100)
        assert seen == [100, 200]

    def test_callback_in_convergence_mode_and_resume(self, tmp_path):
        path = str(tmp_path / "chain.h5")
        seen = []
        self._sampler().run(nwalkers=8, nsteps=150, progress=False, seed=0,
                            backend=path)
        # resumed run: callback keyed to the backend's total iteration count
        self._sampler().run(nwalkers=8, max_steps=120, progress=False,
                            backend=path, convergence=True, check_every=1000,
                            callback=lambda s: seen.append(s.iteration),
                            callback_every=100)
        assert seen == [200]

    def test_bad_callback_every(self):
        with pytest.raises(ValueError):
            self._sampler().run(nwalkers=8, nsteps=10, progress=False,
                                callback=lambda s: None, callback_every=0)


class TestSamplers:
    @pytest.mark.slow
    def test_emcee_uvlf_recovery(self):
        MUV, phi, sigma, truth = _make_uvlf_data(seed=1)
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), catch_errors=False,
            hmf_points=256)
        res = EmceeSampler(params, like).run(
            nwalkers=20, nsteps=300, progress=False, seed=1)
        s = res.summary()
        assert abs(s["eps0"]["median"] - 0.19) < 0.06
        assert abs(s["logMc"]["median"] - 11.64) < 0.25

    def test_processes_and_pool_are_mutually_exclusive(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        params = ParameterSet([Parameter("eps0", Uniform(0.05, 0.4))])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params))
        with pytest.raises(ValueError):
            EmceeSampler(params, like).run(processes=2, pool=object())

    @pytest.mark.slow
    def test_emcee_processes_parallel_runs(self):
        # The processes= path builds the likelihood once per worker and returns
        # finite results (UVLF-only keeps the per-call cost low).
        MUV, phi, sigma, _ = _make_uvlf_data(seed=2)
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params))
        res = EmceeSampler(params, like).run(
            nwalkers=8, nsteps=10, processes=2, progress=False, seed=0)
        assert res.samples.shape[1] == 2
        assert np.all(np.isfinite(res.extras["log_prob"]))

    @pytest.mark.slow
    def test_dynesty_uvlf_recovery_and_evidence(self):
        MUV, phi, sigma, truth = _make_uvlf_data(seed=0)
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), catch_errors=False,
            hmf_points=256)
        res = DynestySampler(params, like).run(
            nlive=100, dlogz=0.1, print_progress=False, seed=2)
        s = res.summary()
        assert np.isfinite(res.log_evidence)
        assert abs(s["eps0"]["median"] - 0.19) < 0.06
        assert abs(s["logMc"]["median"] - 11.64) < 0.25


# --------------------------------------------------------------------------
# Live clustering forward model (slow; skips on env incompatibility)
# --------------------------------------------------------------------------
class TestClusteringLive:
    @pytest.mark.slow
    def test_clustering_predict_finite(self):
        pytest.importorskip("halomod")
        theta = np.array([1.5, 5.0, 20.0, 100.0, 500.0, 2000.0])
        clu = Dataset.clustering(
            z=5.4, theta=theta, w=np.ones_like(theta),
            sigma=0.2 * np.ones_like(theta), MUV_thresh1=-18.0,
            corr_kwargs=dict(znum=30, theta_num=25))
        like = GaussianLikelihood([clu], ModelParametrization("fixed_z"),
                                  catch_errors=False)
        try:
            pred = like.predict_all({"eps0": 0.19})[clu.label]["model"]
        except Exception as exc:  # halomod/camb/version incompatibility
            pytest.skip(f"halomod model construction failed in this env: {exc}")
        assert pred.shape == theta.shape
        assert np.all(np.isfinite(pred))


# --------------------------------------------------------------------------
# Convergence loop, HDF backend/resume, and save/load
# --------------------------------------------------------------------------
class TestConvergenceAndCheckpoint:
    def _tiny_problem(self, seed=0):
        MUV, phi, sigma, truth = _make_uvlf_data(seed=seed, n=8)
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params),
            catch_errors=False, hmf_points=256)
        return params, like, truth

    @pytest.mark.slow
    def test_convergence_stops_early(self):
        params, like, _ = self._tiny_problem(seed=1)
        res = EmceeSampler(params, like).run(
            nwalkers=16, convergence=True, max_steps=4000, check_every=100,
            n_tau=25, tau_change=0.05, progress=False, seed=1)
        assert res.extras["converged"] is True
        # stopped before the cap
        assert res.extras["n_iterations"] < 4000
        assert res.extras["autocorr_time"] is not None

    @pytest.mark.slow
    def test_max_steps_cap_when_not_converged(self):
        params, like, _ = self._tiny_problem(seed=2)
        # absurd criterion (n_tau huge) -> never "converged" -> hits the cap
        res = EmceeSampler(params, like).run(
            nwalkers=16, convergence=True, max_steps=300, check_every=100,
            n_tau=100000, progress=False, seed=2)
        assert res.extras["converged"] is False
        assert res.extras["n_iterations"] == 300

    @pytest.mark.slow
    def test_hdf_backend_resume_grows_chain(self, tmp_path):
        params, like, _ = self._tiny_problem(seed=3)
        h5 = str(tmp_path / "chain.h5")
        EmceeSampler(params, like).run(
            nwalkers=16, nsteps=100, backend=h5, progress=False, seed=3)
        import emcee
        assert emcee.backends.HDFBackend(h5).iteration == 100
        # resume: same backend, more steps, iteration count grows
        EmceeSampler(params, like).run(
            nwalkers=16, nsteps=50, backend=h5, progress=False, seed=4)
        assert emcee.backends.HDFBackend(h5).iteration == 150

    @pytest.mark.slow
    def test_convergence_resume_from_backend(self, tmp_path):
        params, like, _ = self._tiny_problem(seed=5)
        h5 = str(tmp_path / "chain.h5")
        EmceeSampler(params, like).run(
            nwalkers=16, nsteps=100, backend=h5, progress=False, seed=5)
        # convergence-mode resume must read the last state from the backend
        res = EmceeSampler(params, like).run(
            nwalkers=16, convergence=True, max_steps=100, check_every=50,
            n_tau=100000, backend=h5, progress=False, seed=6)
        assert res.extras["n_iterations"] == 200

    def test_ndim_mismatch_on_resume_raises(self, tmp_path):
        params, like, _ = self._tiny_problem(seed=7)
        h5 = str(tmp_path / "chain.h5")
        EmceeSampler(params, like).run(
            nwalkers=16, nsteps=20, backend=h5, progress=False, seed=7)
        # a different-dimension parameter set cannot resume the same backend
        p2 = ParameterSet([Parameter("eps0", Uniform(0.05, 0.4))])
        like2 = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=np.linspace(-22, -17, 8),
                          phi=np.ones(8), sigma=np.ones(8))],
            ModelParametrization("fixed_z", p2), hmf_points=256)
        with pytest.raises(ValueError):
            EmceeSampler(p2, like2).run(
                nwalkers=16, nsteps=20, backend=h5, progress=False)

    def test_result_save_load_roundtrip(self, tmp_path):
        from halogal.inference.results import InferenceResult
        names = ["a", "b"]
        samples = np.random.default_rng(0).normal(size=(200, 2))
        res = InferenceResult(
            names=names, samples=samples, backend="emcee",
            extras={"converged": True, "burnin": 33, "thin": 1,
                    "acceptance_fraction": 0.4,
                    "autocorr_time": np.array([12.0, 15.0]),
                    "sampler": object()})   # live object must be dropped
        path = res.save(str(tmp_path / "out"))
        loaded = InferenceResult.load(path)
        assert loaded.names == names
        assert np.allclose(loaded.samples, samples)
        assert loaded.extras["converged"] is True
        assert loaded.extras["burnin"] == 33
        assert "sampler" not in loaded.extras
        np.testing.assert_allclose(
            loaded.extras["autocorr_time"], [12.0, 15.0])


# --------------------------------------------------------------------------
# Input validation and robustness guards
# --------------------------------------------------------------------------
class TestValidation:
    def test_dataset_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="non-finite"):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1e-3, np.nan],
                         sigma=[1e-4, 1e-4])
        with pytest.raises(ValueError, match="strictly positive"):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1e-3, 1e-3],
                         sigma=[1e-4, 0.0])
        with pytest.raises(ValueError, match="symmetric"):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1e-3, 1e-3],
                         cov=[[1.0, 0.5], [0.0, 1.0]])
        with pytest.raises(ValueError, match="positive definite"):
            Dataset.uvlf(z=6, MUV=[-20, -19], phi=[1e-3, 1e-3],
                         cov=[[1.0, 2.0], [2.0, 1.0]])

    def test_clustering_threshold_order_and_theta(self):
        with pytest.raises(ValueError, match="brighter"):
            Dataset.clustering(z=6, theta=[1, 2], w=[1, 1], sigma=[1, 1],
                               MUV_thresh1=-20, MUV_thresh2=-19)
        with pytest.raises(ValueError, match="strictly positive"):
            Dataset.clustering(z=6, theta=[0, 2], w=[1, 1], sigma=[1, 1],
                               MUV_thresh1=-20)

    def test_separation_range_is_enforced(self):
        clu = Dataset.clustering(z=6, theta=[0.5, 10.0], w=[1, 1],
                                 sigma=[1, 1], MUV_thresh1=-20)
        clu.check_separation_range(np.logspace(-1, 3, 20))     # inside: ok
        with pytest.raises(ValueError, match="model grid"):
            clu.check_separation_range(np.logspace(0, 3, 20))  # 0.5 < 1.0

    def test_duplicate_labels_rejected(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        d1 = Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)
        d2 = Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)
        with pytest.raises(ValueError, match="unique"):
            GaussianLikelihood([d1, d2], ModelParametrization("fixed_z"))

    def test_fixed_z_with_several_redshifts_warns(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        d1 = Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)
        d2 = Dataset.uvlf(z=6.0, MUV=MUV, phi=phi, sigma=sigma)
        with pytest.warns(UserWarning, match="fixed_z"):
            GaussianLikelihood([d1, d2], ModelParametrization("fixed_z"))

    def test_initial_value_outside_prior_rejected(self):
        with pytest.raises(ValueError, match="outside its prior"):
            Parameter("eps0", Uniform(0.05, 0.4), value=0.9)

    def test_unphysical_evolved_parameters_give_minus_inf(self):
        # sigma_UV(z) = -0.2 z + 0.74 < 0 at z = 5.4. Without the guard the
        # model returns a finite (meaningless) UVLF and a finite likelihood.
        # (Only without a scatter floor: with one, the default since
        # 2026-12-16, the model scatter stays positive whatever sigma_UV.)
        MUV, phi, sigma, _ = _make_uvlf_data()
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma, label="u")],
            ModelParametrization("evolution"), catch_errors=False,
            hmf_points=256, model_kwargs={"sigma_min": 0.0})
        assert np.isfinite(like.log_likelihood({}))
        bad = {"d_sigmaUV_dz": -0.2}
        assert like.log_likelihood(bad) == -np.inf
        assert like.chi2(bad) == np.inf
        with pytest.raises(ValueError, match="Unphysical"):
            like.check(bad)
        assert like.ndata == MUV.size

    def test_is_physical(self):
        mp = ModelParametrization("fixed_z")
        good = mp.params_for_redshift({}, 5.4)
        assert mp.is_physical(good)
        assert not mp.is_physical(dict(good, eps0=-0.1))
        assert not mp.is_physical(dict(good, sigma_UV=0.0))
        assert not mp.is_physical(dict(good, a=np.nan))
        # an absurd log-mass overflows to inf instead of raising
        assert not mp.is_physical(mp.params_for_redshift({"logMc": 400.0}, 5.4))

    def test_bad_initial_walkers_rejected(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        params = ParameterSet([Parameter("eps0", Uniform(0.05, 0.4))])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), hmf_points=256)
        sampler = EmceeSampler(params, like)
        with pytest.raises(ValueError, match="shape"):
            sampler.run(nwalkers=8, nsteps=2, initial=np.full((4, 1), 0.2),
                        progress=False)
        with pytest.raises(ValueError, match="outside the prior"):
            sampler.run(nwalkers=8, nsteps=2, initial=np.full((8, 1), 0.9),
                        progress=False)

    def test_setup_error_surfaces_before_workers_start(self):
        # With processes=, a setup error raised only inside the Pool
        # initializer makes multiprocessing respawn workers forever (a silent
        # hang). It must be raised in the parent instead.
        pytest.importorskip("halomod")
        theta = np.array([2.0, 10.0, 100.0])
        clu = Dataset.clustering(
            z=5.4, theta=theta, w=np.ones(3), sigma=np.ones(3),
            MUV_thresh1=-20.0,
            corr_kwargs=dict(exclusion_model="NOT_A_REAL_MODEL"))
        params = ParameterSet([Parameter("eps0", Uniform(0.05, 0.4))])
        like = GaussianLikelihood([clu], ModelParametrization("fixed_z", params))
        with pytest.raises(Exception):
            EmceeSampler(params, like).run(
                nwalkers=8, nsteps=2, processes=2, progress=False)
        with pytest.raises(Exception):
            DynestySampler(params, like).run(
                nlive=20, processes=2, print_progress=False)

    def test_dynesty_processes_and_pool_are_mutually_exclusive(self):
        MUV, phi, sigma, _ = _make_uvlf_data()
        params = ParameterSet([Parameter("eps0", Uniform(0.05, 0.4))])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), hmf_points=256)
        with pytest.raises(ValueError):
            DynestySampler(params, like).run(processes=2, pool=object())


class TestSamplerAgreement:
    @pytest.mark.slow
    def test_dynesty_processes_matches_emcee(self):
        # Same problem through both backends (dynesty in parallel): the
        # posteriors must agree to well within their widths.
        MUV, phi, sigma, _ = _make_uvlf_data(seed=4)
        params = ParameterSet([
            Parameter("eps0", Uniform(0.05, 0.4)),
            Parameter("logMc", Uniform(11.0, 12.3)),
        ])
        like = GaussianLikelihood(
            [Dataset.uvlf(z=5.4, MUV=MUV, phi=phi, sigma=sigma)],
            ModelParametrization("fixed_z", params), catch_errors=False,
            hmf_points=256)
        em = EmceeSampler(params, like).run(
            nwalkers=20, nsteps=250, progress=False, seed=4).summary()
        dy = DynestySampler(params, like).run(
            nlive=100, dlogz=0.1, processes=2, print_progress=False,
            seed=4).summary()
        for name in ("eps0", "logMc"):
            width = 0.5 * (em[name]["upper"] + em[name]["lower"])
            assert abs(em[name]["median"] - dy[name]["median"]) < width
            ratio = (dy[name]["upper"] + dy[name]["lower"]) / (2 * width)
            assert 0.5 < ratio < 2.0
