"""Tests of the scatter sigma_UV^2 = sigma_UV_0^2 + dM_UV^2 p (1 - p)."""

import numpy as np
import pytest

from halogal import HODModel
from halogal.inference import ModelParametrization, Parameter, ParameterSet
from halogal.inference import Uniform
from halogal.model import Observables, duty_cycle_scatter

MH = np.logspace(8, 13, 41)


def parametrization(**kw):
    names = ("eps0_0", "eps0_1", "logMc_0", "a_zlo", "a_zhi", "b_0", "b_1",
             "sigma_UV_0", "f_duty")
    ps = ParameterSet([Parameter(n, Uniform(-50, 50)) for n in names])
    kw = {**dict(knee_vcirc=True, sigma_duty=True), **kw}
    return ps, ModelParametrization("powerlaw", ps, z_pivot=2.0, z_lo=2.0,
                                    z_hi=12.5, pivots={"logMc": 7.0}, **kw)


def test_formula():
    eta = (MH / 1e11) ** -0.6
    expected = 2.5 * np.log10(1 + eta) * np.sqrt(0.2 * 0.8)
    np.testing.assert_allclose(duty_cycle_scatter(MH, 0.6, 1e11, 0.2),
                               expected)
    np.testing.assert_allclose(duty_cycle_scatter(MH, 0.6, 1e11, 0.8),
                               expected)
    # only below Mknee
    np.testing.assert_array_equal(
        duty_cycle_scatter(MH, 0.6, 1e11, 0.2, Mknee=1e11),
        np.where(MH < 1e11, duty_cycle_scatter(MH, 0.6, 1e11, 0.2), 0.0))
    # sigma_UV is added in quadrature (the softplus only acts near 0)
    model = HODModel(z=7.0, a=0.6, sigma_UV=0.5, f_duty=0.2, Mload=1e11,
                     sigma_min=0.0)
    np.testing.assert_allclose(model.scatter(MH),
                               np.where(MH < model.Mc, np.sqrt(
                                   0.5 ** 2 + expected ** 2), 0.5), rtol=1e-4)
    assert model.scatter(1e30) == pytest.approx(0.5, rel=1e-4)
    # the default Mload is the knee; the floor holds above it
    ref = HODModel(z=7.0, a=0.6, Mc=1e11, sigma_UV=0.0, f_duty=0.2)
    np.testing.assert_allclose(ref.scatter(MH), HODModel(
        z=7.0, a=0.6, Mc=1e11, sigma_UV=0.0, f_duty=0.2,
        Mload=1e11).scatter(MH))
    assert ref.scatter(1e15) == pytest.approx(0.3, abs=0.01)


def test_mass_loading_is_inverse_low_mass_sfe_and_vc_only():
    # SFE = 2 eps0(z_c) / eta well below the knee at every z, although eps0
    # evolves, and the same scatter for equal v_c ~ Mh^(1/3) (1+z)^(1/2)
    ps, mp = parametrization()
    named = ps.to_dict([0.08, 3.0, 11.8, 0.6, 0.6, 0.4, 0.0, 0.4, 0.2])
    eps7 = mp.params_for_redshift(named, 7.0)["eps0"]
    at7 = HODModel(z=7.0, **mp.params_for_redshift(named, 7.0))
    for z in (2.0, 7.0, 12.5):
        p = mp.params_for_redshift(named, z)
        shift = ((1 + z) / 8.0) ** -1.5
        assert p["Mload"] == pytest.approx(10 ** 11.8 * shift)
        model = HODModel(z=z, **p)
        eta = (1e5 / p["Mload"]) ** -p["a"]
        assert model.star_formation_efficiency(1e5) == pytest.approx(
            2 * eps7 / eta, rel=1e-3)
        low = (MH < at7.Mc) & (MH * shift < model.Mc)   # below both knees
        assert low.sum() >= 5
        np.testing.assert_allclose(model.scatter(MH * shift)[low],
                                   at7.scatter(MH)[low])
        assert model.scatter(1.01 * model.Mc) == pytest.approx(0.4, abs=0.01)
        assert p["sigma_UV"] == 0.4


def test_reference_without_f_duty_resets_the_model():
    ps, mp = parametrization()
    obs = Observables(HODModel(z=7.0))
    muv = np.array([-21.0, -19.0])
    published = ModelParametrization("powerlaw").params_for_redshift({}, 7.0)
    expected = obs.luminosity_function(muv, **published)
    on = mp.params_for_redshift(
        ps.to_dict([0.08, 3.0, 11.8, 0.6, 0.6, 0.4, 0.0, 0.4, 0.2]), 7.0)
    assert not np.allclose(obs.luminosity_function(muv, **on), expected)
    off = mp.params_for_redshift({}, 7.0)
    assert off["f_duty"] is None and mp.is_physical(off)
    np.testing.assert_allclose(obs.luminosity_function(muv, **off), expected)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="needs knee_vcirc"):
        ModelParametrization("powerlaw", sigma_duty=True)
    with pytest.raises(ValueError, match="needs knee_vcirc"):
        parametrization(sigma_vcirc=True)
    ps, _ = parametrization()
    for bad in (ps.parameters + [Parameter("sigma_UV_1", Uniform(0, 1))],
                [p for p in ps.parameters if p.name != "sigma_UV_0"]):
        with pytest.raises(ValueError, match="sigma_UV_0 and f_duty only"):
            ModelParametrization("powerlaw", ParameterSet(bad), z_lo=2.0,
                                 z_hi=12.5, knee_vcirc=True, sigma_duty=True)
    with pytest.raises(ValueError, match="f_duty"):
        HODModel(z=7.0, f_duty=1.5)
    assert HODModel(z=7.0).f_duty is None
    assert "f_duty" not in repr(HODModel(z=7.0))
