"""Tests of the minimum virial temperature of haloes hosting galaxies."""

import numpy as np
import pytest

from halogal import HODModel
from halogal.cosmology import virial_temperature_mass
from halogal.model import MstarHODModel, Observables

MUV = np.array([-22.0, -20.0, -18.0])


def test_mass_matches_barkana_loeb():
    # their eq. 26: T_vir = 1.98e4 K (mu/0.6) (M h / 1e8)^(2/3) x
    # [Om / Om(z) Delta_c / 18 pi^2]^(1/3) (1 + z) / 10; Om(z) -> 1
    from colossus.cosmology import cosmology
    cosmo = cosmology.getCurrent()
    for z in (7.0, 12.5):
        M = virial_temperature_mass(1e4, z)
        T = (1.98e4 * (M * cosmo.h / 1e8) ** (2 / 3) * cosmo.Om0 ** (1 / 3)
             * (1 + z) / 10)
        assert T == pytest.approx(1e4, rel=0.03)


def test_mass_scaling():
    m = virial_temperature_mass
    assert m(4e4, 9.0) == pytest.approx(8 * m(1e4, 9.0))
    assert m(1e4, 15.0) == pytest.approx(m(1e4, 7.0) * 2 ** -1.5, rel=0.01)
    assert m(1e4, 9.0, mu=1.2) == pytest.approx(m(1e4, 9.0) * 2 ** -1.5)


@pytest.mark.parametrize("cls, thresh", [(HODModel, -19.0),
                                         (MstarHODModel, 9.0)])
def test_no_galaxies_below_limit(cls, thresh):
    ref, cut = cls(z=7.0), cls(z=7.0, Tvir_min=1e4)
    Mh = np.logspace(6, 13, 200)
    below = Mh < cut.Mh_min
    assert below.any() and cut.Mh_min == virial_temperature_mass(1e4, 7.0)
    assert np.all(cut.Ngal(Mh, thresh)[below] == 0)
    np.testing.assert_array_equal(cut.Ngal(Mh, thresh)[~below],
                                  ref.Ngal(Mh, thresh)[~below])


def test_off_by_default():
    model = HODModel(z=7.0)
    assert model.Tvir_min == 0 and model.Mh_min == 0
    assert "Tvir_min" not in repr(model) + str(model)


def test_removes_low_mass_contribution_only():
    # a scatter rising steeply to low mass fills the UVLF with tiny haloes;
    # with an ordinary scatter the limit changes nothing
    steep = dict(sigma_UV=0.9, dsigma_UV_dlogMh=-1.2)
    def phi(**kw):
        return Observables(HODModel(z=7.0, **kw)).luminosity_function(MUV)
    assert np.all(phi(Tvir_min=1e4, **steep) < 0.5 * phi(**steep))
    np.testing.assert_allclose(phi(Tvir_min=1e4), phi(), rtol=1e-6)


def test_follows_redshift_and_updates():
    model = HODModel(z=7.0, Tvir_min=1e4)
    m7 = model.Mh_min
    model.update_parameters(z=12.5)
    assert model.Mh_min < m7
    model.update_parameters(Tvir_min=0)
    assert model.Mh_min == 0
    assert "Tvir_min=10000" in repr(HODModel(z=7.0, Tvir_min=1e4))
    with pytest.raises(ValueError, match="Tvir_min"):
        HODModel(z=7.0, Tvir_min=-1.0)
