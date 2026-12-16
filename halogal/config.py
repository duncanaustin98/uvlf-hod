"""Configuration and constants for uvlf-hod package."""

from astropy.cosmology import FlatLambdaCDM
from colossus.cosmology import cosmology

# Physical constants
BARYON_FRACTION = 0.176

# ---------------------------------------------------------------------------
# Cosmology: ONE source of truth
# ---------------------------------------------------------------------------
# Every consumer -- Colossus (halo mass function, halo bias), Astropy
# (distances) and halomod/hmf (correlation functions) -- is configured from
# this single dict. They used to be specified separately, which left the UVLF
# and the clustering describing different universes: Colossus ran with
# sigma8=0.81, ns=1.0 while halomod silently fell back to its own Planck18
# defaults of 0.8159 and 0.9667, a 30-48% difference in dn/dlnM at z=8.
#
# NOTE ON ns: 1.0 is not a measured value (Planck gives ~0.965) and looks like
# a placeholder. It is kept here because the fitted HOD parameters in
# DEFAULT_HOD_PARAMS were derived with it, so changing it silently would
# invalidate them. Change it in this one place when you are ready to refit.
DEFAULT_COSMO_PARAMS = {
    'H0': 70.0,
    'Om0': 0.3,
    'Ob0': 0.0469,
    'Tcmb0': 2.725,
    'sigma8': 0.81,
    'ns': 1.0,
}

# Colossus wants 'flat' and its own spelling; derived, never edited by hand.
DEFAULT_COLOSSUS_PARAMS = {
    'flat': True,
    'H0': DEFAULT_COSMO_PARAMS['H0'],
    'Om0': DEFAULT_COSMO_PARAMS['Om0'],
    'Ob0': DEFAULT_COSMO_PARAMS['Ob0'],
    'sigma8': DEFAULT_COSMO_PARAMS['sigma8'],
    'ns': DEFAULT_COSMO_PARAMS['ns'],
}


def halomod_cosmo_kwargs(params=None):
    """Translate halogal's cosmology into halomod/hmf keyword arguments.

    Parameters
    ----------
    params : dict, optional
        Cosmology parameters in halogal's spelling. Defaults to
        ``DEFAULT_COSMO_PARAMS``.

    Returns
    -------
    dict
        ``{'cosmo_params': {...}, 'sigma_8': ..., 'n': ..., 'transfer_model':
        ...}``, ready to splat into ``halomod.TracerHaloModel``.

    Notes
    -----
    halomod takes the background cosmology as ``cosmo_params`` (which override
    its Planck18 default) but the power-spectrum normalisation and tilt as the
    separate top-level arguments ``sigma_8`` and ``n``. Passing only the former
    is the trap this helper exists to close.

    ``transfer_model='EH'`` matches Colossus, whose default transfer function
    is Eisenstein & Hu (1998). halomod defaults to CAMB instead, and that
    mismatch alone left the two halo mass functions differing by 0.21 dex at
    z=8; with EH the residual is 0.077 dex, which is the remaining difference
    between Colossus's ``watson13`` and hmf's ``Watson`` implementations.
    """
    p = DEFAULT_COSMO_PARAMS if params is None else params
    return {
        'cosmo_params': {
            'Om0': p['Om0'],
            'Ob0': p['Ob0'],
            'H0': p['H0'],
        },
        'sigma_8': p['sigma8'],
        'n': p['ns'],
        'transfer_model': p.get('transfer_model', 'EH'),
    }

# Default HOD parameters (from fits at z~5.4)
# Based on Shuntov et al. 2025 2025A&A...699A.231S - see Table with posterior medians
DEFAULT_HOD_PARAMS = {
    'z': 5.4,
    'MUV_thresh1': -16.0,
    'MUV_thresh2': 0.0,
    'eps0': 0.19,        # Star formation efficiency
    'logMc': 11.64,      # log10(Mc/Msun) - characteristic mass
    'a': 0.69,           # Low-mass slope (beta in paper)
    'b': 0.65,           # High-mass slope (gamma in paper)
    'sigma_UV': 0.69,    # UV magnitude scatter (at SIGMA_LOGMH_PIVOT if mass-dependent)
    'dsigma_UV_dlogMh': 0.0,     # d sigma_UV / d log10 Mh (mag/dex); 0 = constant scatter
    # sigma_UV at the two SIGMA_ANCHOR_LOGMH halo masses (inference
    # reparametrization of sigma_UV + slope); equal = constant scatter
    'sigma_UV_Mlo': 0.69,
    'sigma_UV_Mhi': 0.69,
    'sigma_Mstar': 0.3,  # log10 stellar mass scatter (dex); placeholder, not fitted
    'dsigma_Mstar_dlogMh': 0.0,  # d sigma_Mstar / d log10 Mh; 0 = constant scatter
    'Mcut': 9.57,        # log10(Mcut/Msun) - satellite cutoff
    'Msat': 12.65,       # log10(Msat/Msun) - satellite normalization
    'M_min': 9.0,
    'asat': 0.85,        # Satellite power-law slope (alpha_sat in paper)
    'add_dust': True,    # legacy; unused (see halogal.dust / dust=)
    'ffb_delta': 0.15,   # Scatter about halo mass limit for FFB switch-on
    'eps_max_ffb': 1.0,  # Star formation efficiency in the FFB phase
}

# Halo-mass-dependent scatter of the central occupation: a linear law in
# log halo mass,
#   L(Mh) = sigma + dsigma_dlogMh * (log10(Mh / Msun) - SIGMA_LOGMH_PIVOT),
# smoothed by a softplus so that it tends to 0 instead of crossing it:
#   sigma(Mh) = w * ln(1 + exp(L / w)),   w = SIGMA_SOFTPLUS_WIDTH.
# Where L >> w, sigma = L (to within w * exp(-L / w)); where L << 0, sigma
# ~ w * exp(L / w) -> 0; the switch-over is a few w wide. ``sigma`` (e.g.
# sigma_UV) is the scatter at Mh = 10**SIGMA_LOGMH_PIVOT (exactly so for
# sigma >> w). A line given by two anchors (below) is the same whatever the
# pivot. Only applied when the slope is non-zero, or with a floor: models
# take ``sigma_min`` (default SIGMA_MIN), and then
#   sigma(Mh) = sigma_min + w * ln(1 + exp((L - sigma_min) / w)),
# which tends to sigma_min instead of 0 (also for a constant scatter).
# SIGMA_MIN is the default floor (since 2026-12-16; 0 gives the earlier
# behaviour: no floor, a constant scatter used as it is).
SIGMA_MIN = 0.3
SIGMA_LOGMH_PIVOT = 10.5
SIGMA_SOFTPLUS_WIDTH = 0.05
# Alternatively (halogal.inference, sigma_anchors=True) the line is given by
# its values at two halo masses, sigma_UV_Mlo at 10**SIGMA_ANCHOR_LOGMH[0]
# and sigma_UV_Mhi at 10**SIGMA_ANCHOR_LOGMH[1] Msun, and converted to
# sigma_UV (at the pivot) and dsigma_UV_dlogMh before the model is called.
SIGMA_ANCHOR_LOGMH = (9.5, 11.5)

# Redshift evolution parameters (linear parametrization)
# param(z) = d_param_dz * z + C_param
DEFAULT_REDSHIFT_EVOLUTION = {
    'd_eps0_dz': 0.02,
    'C_eps0': 0.09,
    'd_logMc_dz': 0.14,
    'C_logMc': 10.86,
    'd_a_dz': 0.01,      # beta in paper
    'C_a': 0.62,
    'd_b_dz': -0.06,     # gamma in paper
    'C_b': 0.97,
    'd_sigmaUV_dz': -0.03,
    'C_sigmaUV': 0.74,
    # Shuntov+25 scatter is mass-independent: zero halo-mass slope at all z
    'd_dsigmaUV_dlogMh_dz': 0.0,
    'C_dsigmaUV_dlogMh': 0.0,
    # ... equivalently sigma_UV(z) at both anchor masses
    'd_sigmaUV_Mlo_dz': -0.03,
    'C_sigmaUV_Mlo': 0.74,
    'd_sigmaUV_Mhi_dz': -0.03,
    'C_sigmaUV_Mhi': 0.74,
    'd_Mcut_dz': 0.84,
    'C_Mcut': 5.06,
    'd_Msat_dz': 0.06,
    'C_Msat': 12.38,
    'd_asat_dz': 0.04,
    'C_asat': 0.56,
}

# Beta-magnitude relation parameters (Bouwens 2013-14)
BETA_Z_DATA = [2.5, 3.8, 5.0, 5.9, 7.0, 8.0]
BETA_MUV_AT_M0 = [-1.7, -1.85, -1.91, -2.00, -2.05, -2.13]
DBETA_DMUV = [-0.20, -0.11, -0.14, -0.20, -0.20, -0.15]
BETA_MUV0 = -19.5
BETA_C = -2.33

# Dust attenuation parameters: Meurer et al. (1999) A_1600 = C0 + C1 * beta
DUST_C0 = 4.43
DUST_C1 = 1.99                        # dA_UV / dbeta
DUST_BETA_INTR = -DUST_C0 / DUST_C1   # intrinsic (dust-free) beta, ~ -2.226
DUST_SIGMA_BETA = 0.34
DUST_Z_MAX = 8.0                      # legacy dust_attenuation(high_z_dust=False)
# How the beta scatter enters the attenuation: "luminosity", "mean" or "none"
# (see halogal.dust.BetaDust).
DUST_SCATTER_AVERAGE = "luminosity"

# EPOCHS Paper-1 beta-M_UV fits: each parameter is A0 + A1 * (z - z_pivot),
# fitted over z_range to beta(M_UV = M0), dbeta/dM_UV and sigma_beta in bins
# of 6.5 < z < 13.5 (EPOCHS-v2/Paper-1/fig6_linear_z.py). Use with
# halogal.dust.LinearBetaMUV.epochs_paper1().
EPOCHS_PAPER1_BETA_MUV = {
    'beta_M0': (-2.2979, -0.03017),
    'dbeta_dMUV': (-0.06116, 0.02370),
    'sigma_beta': (0.3590, 0.02009),
    'z_pivot': 7.0,
    'M0': -19.0,
    'z_range': (6.5, 13.5),
}

# SFR-to-UV conversion factor
C_UV_SALPETER = 1.15e-28  # (M_sun yr^-1) / (erg s^-1 Hz^-1)
C_UV_CHABRIER = 0.72e-28  # (M_sun yr^-1) / (erg s^-1 Hz^-1)

# Use Salpeter by default
C_UV_DEFAULT = C_UV_SALPETER

# Numerical parameters
HMF_NUM_POINTS = 2048
HMF_M_MIN = 6  # log10(M/M_sun)
HMF_M_MAX = 15  # log10(M/M_sun)


class CosmologyConfig:
    """Class to manage cosmology configurations."""
    
    def __init__(self, **kwargs):
        """Initialize cosmology with custom parameters."""
        self.params = {**DEFAULT_COSMO_PARAMS, **kwargs}
        self.colossus_params = {**DEFAULT_COLOSSUS_PARAMS, **kwargs}
        self._setup_cosmologies()
    
    def _setup_cosmologies(self):
        """Setup Astropy and Colossus cosmologies."""
        # Astropy cosmology
        self.astropy_cosmo = FlatLambdaCDM(
            H0=self.params['H0'],
            Om0=self.params['Om0'],
            Tcmb0=self.params.get('Tcmb0', 2.725),
            Ob0=self.params.get('Ob0', 0.0469)
        )
        
        # Colossus cosmology
        cosmology.setCosmology('custom', **self.colossus_params)
        self.colossus_cosmo = cosmology.getCurrent()

    def halomod_params(self):
        """Keyword arguments configuring halomod with THIS cosmology.

        Returns
        -------
        dict
            ``{'cosmo_params': {...}, 'sigma_8': ..., 'n': ...}``.

        Examples
        --------
        >>> cfg = CosmologyConfig(H0=67.4)
        >>> model = halomod.TracerHaloModel(z=8.0, **cfg.halomod_params())
        """
        return halomod_cosmo_kwargs(self.params)

    def __repr__(self):
        return (f"CosmologyConfig(H0={self.params['H0']}, "
                f"Om0={self.params['Om0']}, sigma8={self.params['sigma8']}, "
                f"ns={self.params['ns']})")


# Default cosmology instance
default_cosmology = CosmologyConfig()