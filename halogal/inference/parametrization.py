"""Mapping from the sampling vector to per-redshift model parameters.

This is the layer that unifies the two redshift regimes behind a single
likelihood. Given the named parameter dictionary produced by a
:class:`~halogal.inference.parameters.ParameterSet`, a
:class:`ModelParametrization` returns, for any redshift, the dictionary of
**model** HOD parameters that :class:`~halogal.model.Observables` consumes
(``eps0, Mc, a, b, sigma_UV, dsigma_UV_dlogMh, Mcut, Msat, asat`` with
*linear* masses in M_sun).

``dsigma_UV_dlogMh`` is the halo-mass slope of the UV scatter,
``sigma_UV(Mh) = sigma_UV + dsigma_UV_dlogMh * log10(Mh / 10**10.5)`` (see
:meth:`halogal.model.BaseHODModel.scatter`). It defaults to 0 in every mode
(constant scatter, as in Shuntov+25), so it only matters when it is sampled
(``dsigma_UV_dlogMh`` in ``fixed_z`` mode; its ``d_dsigmaUV_dlogMh_dz`` /
``C_dsigmaUV_dlogMh``, ``dsigma_UV_dlogMh_0`` / ``_1``, ... in the evolving
modes, which make both the scatter and its mass slope depend on redshift).

With ``sigma_anchors=True`` the same line is instead sampled through its
values at two halo masses, ``sigma_UV_Mlo`` at ``10**9.5`` and
``sigma_UV_Mhi`` at ``10**11.5`` M_sun (``config.SIGMA_ANCHOR_LOGMH``),
each evolving with z like any other parameter (``sigma_UV_Mlo_0``, ...).
In ``powerlaw`` mode the two anchors may instead share one exponent,
``sigma_UV_1`` (the redshift exponent of sigma_UV as a whole): give
``sigma_UV_Mlo_0``, ``sigma_UV_Mhi_0`` and ``sigma_UV_1``, and the whole
line scales as ``((1 + z) / (1 + z_pivot))**sigma_UV_1``, keeping its shape.
:meth:`ModelParametrization.params_for_redshift` converts them to
``sigma_UV`` and ``dsigma_UV_dlogMh`` at each z, so the model only ever sees
those two. Flat priors on two scatters are easier to set than one on a
slope.

Three modes:

``"fixed_z"``
    The sampled quantities *are* the HOD parameters at a single redshift.
    Masses are sampled in ``log10`` (``logMc``, ``logMcut``, ``logMsat``).

``"evolution"``
    The sampled quantities are the linear redshift-evolution coefficients
    (``d_<x>_dz``, ``C_<x>``) and the per-bin HOD parameters are evaluated with
    :class:`~halogal.models.parametrization.RedshiftParametrization` -- the same
    engine underlying the package's ``*_fz`` helpers. Coefficient names match
    :data:`halogal.config.DEFAULT_REDSHIFT_EVOLUTION` so fits can be compared to
    the published values directly. The mass coefficients act in ``log10`` space.

``"powerlaw"``
    Power-law redshift evolution normalised at a pivot redshift ``z_pivot``,
    ``A(z) = A_0 * ((1 + z) / (1 + z_pivot))**A_1``. The coefficients are
    named ``<x>_0`` (the value at ``z_pivot``) and ``<x>_1`` (the exponent),
    with ``<x>`` the fixed-z sampling name: ``eps0_0``, ``eps0_1``, ...,
    ``logMc_0``, ``logMc_1``. For masses ``logM_0`` is ``log10 M`` at the pivot
    and ``logM_1`` the exponent of ``M``, i.e.
    ``log10 M(z) = logM_0 + logM_1 * log10((1 + z) / (1 + z_pivot))``.
    A parameter may instead evolve linearly in (1 + z) about the pivot:
    ``<x>_0`` (its value at the pivot) and ``<x>_d1pz`` give
    ``A(z) = A_0 + A_d1pz * [(1 + z) / (1 + z_pivot) - 1]``, linear in
    ``log10`` for the masses (``log10 M(z) = logM_0 + logM_d1pz *
    [(1 + z) / (1 + z_pivot) - 1]``) and for ``eps0`` (``log10 eps0(z) =
    log10 eps0_0 + eps0_d1pz * [(1 + z) / (1 + z_pivot) - 1]``, so eps0 stays
    positive; :data:`LINEAR_IN_LOG10`). ``<x>_d1pz`` is the change of A from
    the pivot to where 1 + z has doubled from 1 + z_pivot.
    A parameter may have a pivot of its own (constructor argument
    ``pivots``, e.g. ``{"logMc": 7.0}``): its ``<x>_0`` is then the value
    at that redshift, whatever ``z_pivot`` is -- so ``<x>_0`` can be held
    fixed at a given redshift while ``<x>_1`` is sampled.
    With ``knee_vcirc=True`` the evolution of the SFE knee Mc is not free but
    follows from those of eps0 and the low-mass slope a, as if feedback in
    low-mass haloes depended on their circular velocity alone. There
    ``eps = 2 eps0 (Mh / Mc)**a``; with ``v_c ~ Mh**(1/3) (1 + z)**(1/2)``
    (fixed virial overdensity, matter domination), ``eps ~ v_c**(3a)`` at
    every z requires ``eps0(z) Mc(z)**-a ~ (1 + z)**(3a/2)``, i.e.
    ``Mc(z) = 10**logMc_0 * ((1 + z) / (1 + z_c))**gamma`` with
    ``gamma = eps0_1 / a - 3/2`` and ``z_c`` the pivot of logMc
    (:data:`KNEE_VCIRC_EXPONENT`; Mc is at fixed v_c if eps0 is constant).
    Only ``logMc_0`` is given, and eps0 must have the (``eps0_0``,
    ``eps0_1``) form. If a evolves, a(z) enters gamma at each z: then
    ``eps ~ (v_c / v_0)**(3 a(z))`` with v_0 the circular velocity of the
    knee at z_c.
    Likewise ``sigma_vcirc=True`` makes the scatter a function of circular
    velocity alone: ``sigma_UV(Mh, z) = sigma_UV_0 + s log10(v_c / v_0)``,
    with ``v_0`` the circular velocity of a ``10**10.5`` M_sun halo at the
    pivot ``z_s`` of sigma_UV, so ``log10(v_c / v_0) = 1/3 log10(Mh /
    10**10.5) + 1/2 log10((1 + z) / (1 + z_s))``. Only ``sigma_UV_0`` and s,
    ``dsigma_UV_dlogvc`` (mag per dex of v_c, three times the slope per dex of
    halo mass), are given.
    A scatter linear in log10(1 + z) at fixed halo mass is given by
    ``sigma_UV_0`` and ``dsigma_UV_dlog1pz`` (mag per dex of 1 + z):
    ``sigma_UV(z) = sigma_UV_0 + dsigma_UV_dlog1pz log10((1 + z) / (1 +
    z_s))``, with or without a mass slope ``dsigma_UV_dlogMh``.
    ``sigma_duty=True`` (with ``knee_vcirc`` only) derives the scatter from the
    feedback that sets the knee: ``sigma_UV**2 = sigma_UV_0**2 + [2.5 log10(1 +
    eta)]**2 p (1 - p)``, given by the constant ``sigma_UV_0`` (the scatter at
    high mass) and the duty cycle p = ``f_duty`` alone, with the mass loading
    ``eta = (v_c / v_0)**(-3 a(z))`` the inverse of the low-mass SFE above
    (:func:`~halogal.model.duty_cycle_scatter`): v_0 is the circular velocity
    of the knee at z_c, so ``eta = [Mh / Mload(z)]**(-a)`` with ``Mload =
    10**logMc_0 [(1 + z) / (1 + z_c)]**(-3/2)``, below the knee Mc(z) only:
    eta = 0 for ``Mh >= Mc(z)``.
    A parameter with neither coefficient follows the linear law of
    ``"evolution"`` mode (``d_<x>_dz``, ``C_<x>``; by default the published
    values), so some parameters can evolve as power laws while the rest track
    the published evolution or, with a zero slope, stay constant.

    A parameter may instead be given by its values at two anchor redshifts
    ``z_lo < z_hi`` (constructor arguments): ``<x>_zlo`` = A(z_lo) and
    ``<x>_zhi`` = A(z_hi). It is the same power law, through those two points:
    with ``t = log10((1+z)/(1+z_lo)) / log10((1+z_hi)/(1+z_lo))``,
    ``A(z) = A_zlo * (A_zhi / A_zlo)**t``, whose exponent is
    ``log10(A_zhi / A_zlo) / log10((1+z_hi)/(1+z_lo))`` (and, for masses,
    ``log10 M(z) = logM_zlo + (logM_zhi - logM_zlo) * t``). As the law is
    monotonic in z, A(z) lies between its two anchor values for every
    ``z_lo <= z <= z_hi``: flat priors on the anchors that keep A physical
    keep it physical over the whole range, not only at the fitted bins. Both
    anchors must be positive (non-log parameters); otherwise A(z) is NaN and
    :meth:`ModelParametrization.is_physical` rejects the point.

    Or (non-log parameters only) by ``<x>_zlo`` = A(z_lo) and the ratio
    ``<x>_ratio`` = A(z_hi) / A(z_lo): ``A(z) = A_zlo * ratio**t``, the same
    law. A prior on the ratio then sets the direction of the evolution: a
    ratio in (0, 1] makes A fall monotonically from z_lo to z_hi (exponent
    ``log10(ratio) / log10((1+z_hi)/(1+z_lo)) <= 0``), and keeps A(z) within
    (0, A_zlo] over the whole range.

The ``log10`` -> linear mass conversion lives **only** here, at the boundary
before the model is called.
"""

import math

from ..config import (DEFAULT_HOD_PARAMS, DEFAULT_REDSHIFT_EVOLUTION,
                      SIGMA_ANCHOR_LOGMH, SIGMA_LOGMH_PIVOT)
from ..models.parametrization import RedshiftParametrization

__all__ = [
    "HOD_PARAM_SPEC",
    "SIGMA_ANCHOR_NAMES",
    "SIGMA_SHARED_EXPONENT",
    "KNEE_VCIRC_EXPONENT",
    "sigma_line_from_anchors",
    "sigma_line_at",
    "MODEL_PARAM_NAMES",
    "fixed_z_param_names",
    "evolution_param_names",
    "powerlaw_param_names",
    "anchored_param_names",
    "ratio_param_names",
    "default_fixed_z_values",
    "default_evolution_values",
    "ModelParametrization",
]


# Canonical specification of the nine HOD parameters.
# Each entry: (model_name, sample_name, is_log, slope_name, offset_name)
#   model_name  : key passed to Observables (linear mass for Mc/Mcut/Msat)
#   sample_name : fixed-z sampling-space name (log10 for masses)
#   is_log      : whether the sampled / evolved quantity is log10(mass)
#   slope_name  : evolution slope coefficient name (matches config)
#   offset_name : evolution offset coefficient name (matches config)
HOD_PARAM_SPEC = [
    ("eps0", "eps0", False, "d_eps0_dz", "C_eps0"),
    ("Mc", "logMc", True, "d_logMc_dz", "C_logMc"),
    ("a", "a", False, "d_a_dz", "C_a"),
    ("b", "b", False, "d_b_dz", "C_b"),
    ("sigma_UV", "sigma_UV", False, "d_sigmaUV_dz", "C_sigmaUV"),
    ("dsigma_UV_dlogMh", "dsigma_UV_dlogMh", False,
     "d_dsigmaUV_dlogMh_dz", "C_dsigmaUV_dlogMh"),
    ("Mcut", "logMcut", True, "d_Mcut_dz", "C_Mcut"),
    ("Msat", "logMsat", True, "d_Msat_dz", "C_Msat"),
    ("asat", "asat", False, "d_asat_dz", "C_asat"),
    # sigma_UV at the two SIGMA_ANCHOR_LOGMH halo masses: used instead of
    # sigma_UV and dsigma_UV_dlogMh with sigma_anchors=True (and converted
    # to them, so they never reach the model); ignored otherwise.
    ("sigma_UV_Mlo", "sigma_UV_Mlo", False, "d_sigmaUV_Mlo_dz",
     "C_sigmaUV_Mlo"),
    ("sigma_UV_Mhi", "sigma_UV_Mhi", False, "d_sigmaUV_Mhi_dz",
     "C_sigmaUV_Mhi"),
]

#: Non-log parameters whose linear-in-(1+z) form (``<x>_0``, ``<x>_d1pz``) acts
#: on log10 of the value (the masses are sampled in log10 already).
LINEAR_IN_LOG10 = ("eps0",)

# Sampling names of the parameters sampled in log10 (the masses).
_LOG_SAMPLE_NAMES = {spec[1] for spec in HOD_PARAM_SPEC if spec[2]}

#: The two-mass form of the scatter (sigma_anchors=True), and the names it
#: replaces.
SIGMA_ANCHOR_NAMES = ("sigma_UV_Mlo", "sigma_UV_Mhi")
SIGMA_LINE_NAMES = ("sigma_UV", "dsigma_UV_dlogMh")
#: powerlaw mode with sigma_anchors: one redshift exponent shared by both
#: anchors (the exponent of sigma_UV as a whole), in place of
#: sigma_UV_Mlo_1 and sigma_UV_Mhi_1.
SIGMA_SHARED_EXPONENT = "sigma_UV_1"

#: knee_vcirc: exponent of (1 + z) of the halo mass at fixed circular
#: velocity (v_c ~ Mh**(1/3) (1 + z)**(1/2)), the Mc exponent for constant eps0.
KNEE_VCIRC_EXPONENT = -1.5

#: sigma_vcirc: slope of sigma_UV per dex of halo circular velocity, in place
#: of the mass slope dsigma_UV_dlogMh (= a third of it) and of any evolution
#: coefficient; v_c ~ Mh**(1/3) (1 + z)**(1/2).
SIGMA_VC_SLOPE = "dsigma_UV_dlogvc"

#: Slope of sigma_UV per dex of 1 + z at fixed halo mass (powerlaw mode, with
#: sigma_UV_0): an additive evolution, unlike the exponent sigma_UV_1.
SIGMA_Z_SLOPE = "dsigma_UV_dlog1pz"

#: sigma_duty: duty cycle of the feedback-driven part of the scatter.
SIGMA_DUTY = "f_duty"

# HOD parameter names understood by Observables / HODModel.update_parameters.
MODEL_PARAM_NAMES = [spec[0] for spec in HOD_PARAM_SPEC
                     if spec[0] not in SIGMA_ANCHOR_NAMES]

# Used when neither the parameters nor ``defaults`` give these (e.g. an
# explicit ``defaults`` dict written before they existed): no mass
# dependence.
_FALLBACK_DEFAULTS = {"dsigma_UV_dlogMh": 0.0, "d_dsigmaUV_dlogMh_dz": 0.0,
                      "C_dsigmaUV_dlogMh": 0.0}


def sigma_line_from_anchors(sigma_lo, sigma_hi):
    """``(sigma_UV, dsigma_UV_dlogMh)`` of the line through ``sigma_lo``
    at ``10**SIGMA_ANCHOR_LOGMH[0]`` and ``sigma_hi`` at
    ``10**SIGMA_ANCHOR_LOGMH[1]`` M_sun (``sigma_UV`` at the pivot,
    ``SIGMA_LOGMH_PIVOT``). NaN for both if either anchor is not positive,
    so :meth:`ModelParametrization.is_physical` rejects the point."""
    if not (sigma_lo > 0 and sigma_hi > 0):
        return math.nan, math.nan
    m_lo, m_hi = SIGMA_ANCHOR_LOGMH
    slope = (sigma_hi - sigma_lo) / (m_hi - m_lo)
    return sigma_lo + slope * (SIGMA_LOGMH_PIVOT - m_lo), slope


def sigma_line_at(model_params, log10_Mh):
    """The (pre-softplus) scatter line of ``model_params`` at ``log10_Mh``,
    ``sigma_UV + dsigma_UV_dlogMh * (log10_Mh - SIGMA_LOGMH_PIVOT)``; at the
    anchor masses it returns the anchor values."""
    return (model_params["sigma_UV"] + model_params.get("dsigma_UV_dlogMh", 0.0)
            * (log10_Mh - SIGMA_LOGMH_PIVOT))


def fixed_z_param_names():
    """Sampling-space parameter names for ``fixed_z`` mode."""
    return [spec[1] for spec in HOD_PARAM_SPEC]


def evolution_param_names():
    """Sampling-space parameter names for ``evolution`` mode (two
    coefficients per HOD parameter)."""
    names = []
    for _, _, _, slope_name, offset_name in HOD_PARAM_SPEC:
        names.extend([slope_name, offset_name])
    return names


def powerlaw_param_names():
    """Sampling-space names for ``powerlaw`` mode: ``<x>_0`` (value at the
    pivot redshift) and ``<x>_1`` (exponent of ``1 + z``) per HOD parameter,
    with ``<x>`` the fixed-z sampling name (two per HOD parameter)."""
    names = []
    for _, sample_name, _, _, _ in HOD_PARAM_SPEC:
        names.extend(_powerlaw_names(sample_name))
    return names


def linear_param_names():
    """Sampling-space names of the linear form of ``powerlaw`` mode:
    ``<x>_d1pz`` (dA/d[(1+z)/(1+z_pivot)], with ``<x>_0`` the value at the
    pivot) per HOD
    parameter."""
    return [f"{sample_name}_d1pz" for _, sample_name, _, _, _ in HOD_PARAM_SPEC]


def anchored_param_names():
    """Sampling-space names of the two-anchor form of ``powerlaw`` mode:
    ``<x>_zlo`` and ``<x>_zhi`` (the values at ``z_lo`` and ``z_hi``) per HOD
    parameter (two per HOD parameter)."""
    names = []
    for _, sample_name, _, _, _ in HOD_PARAM_SPEC:
        names.extend(_anchored_names(sample_name))
    return names


def ratio_param_names():
    """Sampling-space names of the ratio form of ``powerlaw`` mode,
    ``<x>_ratio`` = A(z_hi) / A(z_lo), per non-log HOD parameter (it goes
    with ``<x>_zlo``, see :func:`anchored_param_names`)."""
    return [f"{sample_name}_ratio"
            for _, sample_name, is_log, _, _ in HOD_PARAM_SPEC if not is_log]


def _powerlaw_names(sample_name):
    return f"{sample_name}_0", f"{sample_name}_1"


def _anchored_names(sample_name):
    return f"{sample_name}_zlo", f"{sample_name}_zhi"


def default_fixed_z_values():
    """Published fixed-z parameter defaults (from ``DEFAULT_HOD_PARAMS``).

    Masses are returned in ``log10`` space under the sampling-space names
    (``logMc``, ``logMcut``, ``logMsat``); ``config`` stores these log values
    under the keys ``logMc``, ``Mcut``, ``Msat`` respectively.
    """
    hp = DEFAULT_HOD_PARAMS
    return {
        "eps0": hp["eps0"],
        "logMc": hp["logMc"],
        "a": hp["a"],
        "b": hp["b"],
        "sigma_UV": hp["sigma_UV"],
        "dsigma_UV_dlogMh": hp.get("dsigma_UV_dlogMh", 0.0),
        "sigma_UV_Mlo": hp.get("sigma_UV_Mlo", hp["sigma_UV"]),
        "sigma_UV_Mhi": hp.get("sigma_UV_Mhi", hp["sigma_UV"]),
        "logMcut": hp["Mcut"],
        "logMsat": hp["Msat"],
        "asat": hp["asat"],
    }


def default_evolution_values():
    """Published evolution-coefficient defaults (``DEFAULT_REDSHIFT_EVOLUTION``)."""
    return dict(DEFAULT_REDSHIFT_EVOLUTION)


class ModelParametrization:
    """Translate a named parameter dict into per-redshift model parameters.

    Parameters
    ----------
    mode : {"fixed_z", "evolution", "powerlaw"}
        Redshift handling. ``"fixed_z"`` samples HOD parameters directly at one
        redshift; ``"evolution"`` samples the linear evolution coefficients and
        evaluates per-bin parameters; ``"powerlaw"`` evolves each parameter
        with power-law coefficients ``<x>_0``, ``<x>_1`` as
        ``A_0 * ((1 + z) / (1 + z_pivot))**A_1`` -- or through its values
        ``<x>_zlo``, ``<x>_zhi`` at ``z_lo``, ``z_hi`` -- falling back to the
        linear law for parameters without them.
    parameter_set : ParameterSet, optional
        If supplied, its parameter names are validated against the names
        recognised by ``mode`` (typos are rejected).
    use_linear : bool, optional
        Evolution scheme passed to :class:`RedshiftParametrization`:
        ``param(z) = slope * z + offset`` (default) or the ``z / (1 + z)``
        normalised form. Used in ``"evolution"`` mode, and in ``"powerlaw"``
        mode for the parameters that follow the linear law.
    defaults : dict, optional
        Sampling-space values used to fill any parameter the ``ParameterSet``
        does not specify. Defaults to the published values
        (:func:`default_fixed_z_values` / :func:`default_evolution_values`), so
        a user may vary only a subset of parameters and leave the rest at their
        fiducial values. Pass an explicit dict to override. In ``"powerlaw"``
        mode the default is the published linear coefficients, so a parameter
        without power-law coefficients follows the published evolution.
    z_pivot : float, optional
        Pivot redshift of ``"powerlaw"`` mode, where ``A = A_0``. Default 0,
        i.e. ``A_0 * (1 + z)**A_1``.
    pivots : dict, optional
        ``{sampling name: pivot redshift}``: parameters of the
        ``(<x>_0, <x>_1)`` form of ``"powerlaw"`` mode normalised at a
        redshift other than ``z_pivot`` (e.g. ``{"logMc": 7.0}``). Default
        none.
    z_lo, z_hi : float, optional
        Anchor redshifts of the two-anchor form of ``"powerlaw"`` mode
        (``<x>_zlo`` = A(z_lo), ``<x>_zhi`` = A(z_hi)); required, with
        ``z_lo < z_hi``, when any parameter uses that form.
    sigma_anchors : bool, optional
        Give the mass-dependent scatter through its values at the two halo
        masses ``config.SIGMA_ANCHOR_LOGMH`` (``sigma_UV_Mlo``,
        ``sigma_UV_Mhi``, and their evolution coefficients) instead of
        ``sigma_UV`` and ``dsigma_UV_dlogMh``, which may then not be
        sampled. Default False (the anchor names are then rejected).
    knee_vcirc : bool, optional
        ``"powerlaw"`` mode: derive the redshift exponent of Mc from those
        of the low-mass SFE, ``gamma = eps0_1 / a(z) - 3/2`` (feedback set by
        the circular velocity, see the module docstring), instead of
        sampling it: give ``logMc_0`` alone. Default False.
    sigma_vcirc : bool, optional
        ``"powerlaw"`` mode, not with ``sigma_anchors``: a scatter linear in
        log10 of the halo circular velocity (module docstring), given by
        ``sigma_UV_0`` and ``dsigma_UV_dlogvc`` alone, with no
        ``dsigma_UV_dlogMh`` or evolution coefficients. Default False.
    sigma_duty : bool, optional
        With ``knee_vcirc`` only, instead of ``sigma_vcirc``: a scatter set by
        the feedback mass loading and the duty cycle ``f_duty``, in quadrature
        with the constant ``sigma_UV_0`` (module docstring). Default False.
    """

    _VALID_MODES = ("fixed_z", "evolution", "powerlaw")

    def __init__(self, mode, parameter_set=None, use_linear=True, defaults=None,
                 z_pivot=0.0, z_lo=None, z_hi=None, sigma_anchors=False,
                 pivots=None, knee_vcirc=False, sigma_vcirc=False,
                 sigma_duty=False):
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"mode must be one of {self._VALID_MODES}, got {mode!r}"
            )
        self.mode = mode
        self.sigma_anchors = bool(sigma_anchors)
        self.use_linear = use_linear
        self.z_pivot = float(z_pivot)
        self.pivots = {str(k): float(v) for k, v in (pivots or {}).items()}
        known = {spec[1] for spec in HOD_PARAM_SPEC}
        bad = sorted(set(self.pivots) - known)
        if bad:
            raise ValueError(f"pivots: unknown parameter name(s) {bad}")
        if self.pivots and mode != "powerlaw":
            raise ValueError("pivots only apply to mode 'powerlaw'")
        self.knee_vcirc = bool(knee_vcirc)
        if self.knee_vcirc and mode != "powerlaw":
            raise ValueError("knee_vcirc only applies to mode 'powerlaw'")
        self.sigma_vcirc = bool(sigma_vcirc)
        if self.sigma_vcirc and (mode != "powerlaw" or self.sigma_anchors):
            raise ValueError("sigma_vcirc only applies to mode 'powerlaw' "
                             "without sigma_anchors")
        self.sigma_duty = bool(sigma_duty)
        if self.sigma_duty and (not self.knee_vcirc or self.sigma_vcirc
                                or self.sigma_anchors):
            raise ValueError("sigma_duty needs knee_vcirc, without "
                             "sigma_vcirc or sigma_anchors")
        if (z_lo is None) != (z_hi is None):
            raise ValueError("give both z_lo and z_hi, or neither")
        if z_lo is not None and not float(z_lo) < float(z_hi):
            raise ValueError(f"need z_lo < z_hi, got {z_lo}, {z_hi}")
        self.z_lo = None if z_lo is None else float(z_lo)
        self.z_hi = None if z_hi is None else float(z_hi)
        self._evolution = RedshiftParametrization(use_linear=use_linear)
        if defaults is None:
            defaults = (
                default_fixed_z_values() if mode == "fixed_z"
                else default_evolution_values()
            )
        self.defaults = dict(defaults)
        if parameter_set is not None:
            self.validate(parameter_set)

    def required_names(self):
        """All sampling-space names recognised for the chosen mode."""
        if self.mode == "fixed_z":
            return fixed_z_param_names()
        if self.mode == "powerlaw":
            return (powerlaw_param_names() + linear_param_names()
                    + anchored_param_names() + ratio_param_names()
                    + evolution_param_names() + [SIGMA_Z_SLOPE]
                    + ([SIGMA_VC_SLOPE] if self.sigma_vcirc else [])
                    + ([SIGMA_DUTY] if self.sigma_duty else []))
        return evolution_param_names()

    def pivot_of(self, sample_name):
        """Pivot redshift of ``sample_name``'s ``(<x>_0, <x>_1)`` power law:
        its own (``pivots``) or ``z_pivot``."""
        return self.pivots.get(sample_name, self.z_pivot)

    def _powerlaw_form(self, sample_name, available):
        """How a parameter evolves in ``powerlaw`` mode: ``"pivot"``
        (``<x>_0``, ``<x>_1``), ``"linear"`` (``<x>_0``, ``<x>_d1pz``),
        ``"anchored"`` (``<x>_zlo``, ``<x>_zhi``),
        ``"ratio"`` (``<x>_zlo``, ``<x>_ratio``), ``"vcirc"`` (logMc with
        ``knee_vcirc``: ``logMc_0`` alone; sigma_UV and its mass slope with
        ``sigma_vcirc`` or ``sigma_duty``) or ``None`` (the linear law),
        from the names in ``available`` (names or a dict) or ``defaults``.
        An incomplete or ambiguous set of names is an error."""
        def has(name):
            return name in available or name in self.defaults

        amp, exp = _powerlaw_names(sample_name)
        lo, hi = _anchored_names(sample_name)
        ratio = f"{sample_name}_ratio"
        if self._shares_exponent(sample_name, available):
            if has(exp):
                raise ValueError(
                    f"'{sample_name}' has its own exponent {exp} and the "
                    f"shared {SIGMA_SHARED_EXPONENT}; give one")
            exp = SIGMA_SHARED_EXPONENT
        dz = f"{sample_name}_d1pz"
        if self.knee_vcirc and sample_name == "logMc":
            clash = [n for n in (exp, dz, lo, hi) if has(n)]
            if clash:
                raise ValueError(f"knee_vcirc sets the evolution of Mc from "
                                 f"eps0 and a: give {amp} only, not {clash}")
            if not has(amp):
                return None
            if self._powerlaw_form("eps0", available) != "pivot":
                raise ValueError("knee_vcirc needs the power-law form of "
                                 "eps0 (eps0_0 and eps0_1)")
            return "vcirc"
        if ((self.sigma_vcirc or self.sigma_duty)
                and sample_name in SIGMA_LINE_NAMES):
            needed = (("sigma_UV_0", SIGMA_VC_SLOPE) if self.sigma_vcirc
                      else ("sigma_UV_0", SIGMA_DUTY))
            clash = [n for n in (amp, exp, dz, lo, hi, ratio, SIGMA_Z_SLOPE)
                     if has(n) and n not in needed]
            given = [n for n in needed if has(n)]
            if not given and not clash:   # e.g. the published evolution
                return None
            if clash or len(given) < len(needed):
                raise ValueError(f"sigma_{'vcirc' if self.sigma_vcirc else 'duty'}"
                                 f" gives the scatter by "
                                 f"{' and '.join(needed)} only"
                                 + (f", not {clash}" if clash else ""))
            return "vcirc"
        if sample_name == "sigma_UV" and has(SIGMA_Z_SLOPE):
            clash = [n for n in (exp, dz, lo, hi, ratio) if has(n)]
            if clash or not has(amp):
                raise ValueError(f"{SIGMA_Z_SLOPE} needs {amp} and no other "
                                 "evolution of sigma_UV"
                                 + (f", not {clash}" if clash else ""))
            return "log1pz"
        if has(exp) and has(dz):
            raise ValueError(f"'{sample_name}' has both {exp} (power law) and "
                             f"{dz} (linear in 1 + z); give one")
        if has(dz):
            if not has(amp):
                raise ValueError(f"Linear evolution of '{sample_name}' needs "
                                 f"both {amp} and {dz}")
            if has(_anchored_names(sample_name)[0]):
                raise ValueError(f"'{sample_name}' has both {amp}, {dz} and "
                                 "its anchor values; give one form")
            return "linear"
        if has(amp) != has(exp):
            raise ValueError(f"Power-law evolution of '{sample_name}' needs "
                             f"both {amp} and {exp}")
        if has(hi) and has(ratio):
            raise ValueError(f"'{sample_name}' has both {hi} and {ratio}; "
                             "give one")
        if has(lo) != (has(hi) or has(ratio)):
            raise ValueError(f"Power-law evolution of '{sample_name}' needs "
                             f"both {lo} and {hi} (or {lo} and {ratio})")
        anchored = ("anchored" if has(hi) else "ratio" if has(ratio)
                    else None)
        if has(amp) and anchored:
            raise ValueError(
                f"'{sample_name}' has both power-law forms ({amp}, {exp} and "
                f"{lo}, {hi if anchored == 'anchored' else ratio}); give one")
        if anchored == "ratio" and sample_name in _LOG_SAMPLE_NAMES:
            raise ValueError(f"{ratio}: the ratio form is only for non-log "
                             f"parameters; use {lo} and {hi}")
        if anchored and self.z_lo is None:
            raise ValueError(
                f"'{sample_name}' is given at anchor redshifts ({lo}, "
                f"{hi if anchored == 'anchored' else ratio}): pass z_lo "
                "and z_hi")
        return "pivot" if has(amp) else anchored

    def _shares_exponent(self, sample_name, available):
        """Whether anchor ``sample_name`` takes the shared exponent
        :data:`SIGMA_SHARED_EXPONENT` (``sigma_anchors`` in ``powerlaw``
        mode, with that name in ``available`` or ``defaults``)."""
        return (self.sigma_anchors and self.mode == "powerlaw"
                and sample_name in SIGMA_ANCHOR_NAMES
                and (SIGMA_SHARED_EXPONENT in available
                     or SIGMA_SHARED_EXPONENT in self.defaults))

    def _active_spec(self):
        """The HOD_PARAM_SPEC entries in use: the scatter either as
        ``sigma_UV`` and its slope, or (``sigma_anchors``) as its values at
        the two anchor masses."""
        skip = SIGMA_LINE_NAMES if self.sigma_anchors else SIGMA_ANCHOR_NAMES
        return [spec for spec in HOD_PARAM_SPEC if spec[1] not in skip]

    @staticmethod
    def _names_of(spec):
        """Every sampling-space name of one HOD_PARAM_SPEC entry."""
        _, sample, _, slope, offset = spec
        return {sample, slope, offset, *_powerlaw_names(sample),
                f"{sample}_d1pz", *_anchored_names(sample), f"{sample}_ratio",
                *([SIGMA_Z_SLOPE] if sample == "sigma_UV" else [])}

    def validate(self, parameter_set):
        """Reject unknown parameter names and unresolvable required names.

        Every name in ``parameter_set`` must be a recognised name for the mode
        (guards against typos), and every required name must be resolvable from
        either the parameter set or ``defaults``. Names of the inactive form
        of the scatter (``sigma_UV_Mlo``/``_Mhi`` without ``sigma_anchors``,
        ``sigma_UV``/``dsigma_UV_dlogMh`` with it) are rejected too.
        """
        recognised = set(self.required_names())
        unknown = [
            p.name for p in parameter_set.parameters if p.name not in recognised
        ]
        if unknown:
            raise ValueError(
                f"Unrecognised parameter name(s) for mode '{self.mode}': "
                f"{unknown}. Valid names: {sorted(recognised)}"
            )
        provided = {p.name for p in parameter_set.parameters}
        active = self._active_spec()
        inactive = set().union(*(self._names_of(s) for s in HOD_PARAM_SPEC
                                 if s not in active))
        if self.sigma_anchors and self.mode == "powerlaw":
            inactive.discard(SIGMA_SHARED_EXPONENT)
            if SIGMA_SHARED_EXPONENT in provided and not any(
                    f"{a}_0" in provided or f"{a}_0" in self.defaults
                    for a in SIGMA_ANCHOR_NAMES):
                raise ValueError(
                    f"{SIGMA_SHARED_EXPONENT} (the exponent shared by the "
                    "sigma_UV anchors) needs sigma_UV_Mlo_0 and/or "
                    "sigma_UV_Mhi_0")
        clash = sorted(provided & inactive)
        if clash:
            raise ValueError(
                f"{clash}: " + (
                    "with sigma_anchors=True the scatter is given by "
                    "sigma_UV_Mlo and sigma_UV_Mhi, not sigma_UV / "
                    "dsigma_UV_dlogMh" if self.sigma_anchors else
                    "sigma_UV_Mlo / sigma_UV_Mhi need sigma_anchors=True"))
        if self.mode == "powerlaw":
            needed = []
            for _, sample_name, _, slope_name, offset_name in active:
                if self._powerlaw_form(sample_name, provided) is None:
                    needed += [slope_name, offset_name]
        else:
            needed = recognised - inactive
        unresolvable = [
            n for n in needed
            if n not in provided and n not in self.defaults
            and n not in _FALLBACK_DEFAULTS
        ]
        if unresolvable:
            raise ValueError(
                f"No value (parameter or default) for: {unresolvable}"
            )
        return True

    def knee_exponent(self, named_params, z):
        """Exponent gamma of ``Mc ~ (1 + z)**gamma`` with ``knee_vcirc``,
        ``eps0_1 / a(z) - 3/2`` (constant in z if a is)."""
        if not self.knee_vcirc:
            raise ValueError("knee_exponent needs knee_vcirc=True")
        eps_exp = named_params.get("eps0_1", self.defaults.get("eps0_1"))
        if eps_exp is None:
            raise ValueError("knee_exponent needs eps0_1")
        return self._knee_exponent(
            eps_exp, self.params_for_redshift(named_params, z)["a"])

    @staticmethod
    def _knee_exponent(eps_exp, a):
        # NaN (rejected by is_physical) where the slope is not positive
        return eps_exp / a + KNEE_VCIRC_EXPONENT if a > 0 else math.nan

    def params_for_redshift(self, named_params, z):
        """Return the model HOD parameter dict at redshift ``z``.

        Parameters
        ----------
        named_params : dict
            Named parameter values (e.g. from ``ParameterSet.to_dict``).
        z : float
            Redshift at which to evaluate the parameters.

        Returns
        -------
        dict
            ``{eps0, Mc, a, b, sigma_UV, dsigma_UV_dlogMh, Mcut, Msat,
            asat}`` with masses in linear M_sun, ready to pass to
            :class:`~halogal.model.Observables`. With ``sigma_anchors``,
            ``sigma_UV`` and ``dsigma_UV_dlogMh`` are those of the line
            through the two anchor values at z (NaN if either is not
            positive).
        """
        def lookup(name):
            if name in named_params:
                return named_params[name]
            if name in self.defaults:
                return self.defaults[name]
            return _FALLBACK_DEFAULTS[name]

        out = {}
        for model_name, sample_name, is_log, slope_name, offset_name in (
            self._active_spec()
        ):
            form = (self._powerlaw_form(sample_name, named_params)
                    if self.mode == "powerlaw" else None)
            if form == "vcirc":   # derived from other parameters below
                out[model_name] = None
                continue
            if self.mode == "fixed_z":
                val = lookup(sample_name)
            elif form in ("anchored", "ratio"):
                lo_name, hi_name = _anchored_names(sample_name)
                lo = lookup(lo_name)
                t = (math.log((1.0 + z) / (1.0 + self.z_lo))
                     / math.log((1.0 + self.z_hi) / (1.0 + self.z_lo)))
                if is_log:   # log10 M linear in t (anchored form only)
                    hi = lookup(hi_name)
                    val = lo + (hi - lo) * t
                else:
                    r = (lookup(f"{sample_name}_ratio") if form == "ratio"
                         else lookup(hi_name) / lo if lo > 0 else math.nan)
                    if lo > 0 and r > 0:
                        try:
                            val = lo * r ** t
                        except OverflowError:  # absurd anchors; rejected
                            val = math.inf
                    else:   # no power law through a non-positive anchor
                        val = math.nan
            elif form == "log1pz":
                val = (lookup(f"{sample_name}_0") + lookup(SIGMA_Z_SLOPE)
                       * math.log10((1.0 + z)
                                    / (1.0 + self.pivot_of(sample_name))))
            elif form == "linear":
                amp, dz = (lookup(f"{sample_name}_0"),
                           lookup(f"{sample_name}_d1pz"))
                z_p = self.pivot_of(sample_name)
                dz_term = dz * ((1.0 + z) / (1.0 + z_p) - 1.0)
                if sample_name in LINEAR_IN_LOG10:   # log10 A linear in 1+z
                    if amp > 0:
                        try:
                            val = amp * 10.0 ** dz_term
                        except OverflowError:  # absurd slope; rejected
                            val = math.inf
                    else:
                        val = math.nan
                else:
                    val = amp + dz_term
            elif form == "pivot":
                amp_name, exp_name = _powerlaw_names(sample_name)
                if self._shares_exponent(sample_name, named_params):
                    exp_name = SIGMA_SHARED_EXPONENT
                amp, exponent = lookup(amp_name), lookup(exp_name)
                ratio = (1.0 + z) / (1.0 + self.pivot_of(sample_name))
                if is_log:   # log10 M = logM_0 + logM_1 * log10(ratio)
                    val = amp + exponent * math.log10(ratio)
                else:
                    try:
                        val = amp * ratio ** exponent
                    except OverflowError:  # absurd exponent; rejected
                        val = math.inf
            else:
                slope = lookup(slope_name)
                offset = lookup(offset_name)
                val = float(self._evolution.evaluate(z, slope, offset)[0])
            if is_log:
                try:
                    val = 10.0 ** val
                except OverflowError:  # absurd log-mass; rejected downstream
                    val = math.inf
            out[model_name] = val
        if out["Mc"] is None:   # knee_vcirc
            gamma = self._knee_exponent(lookup("eps0_1"), out["a"])
            try:
                out["Mc"] = 10.0 ** (lookup("logMc_0") + gamma * math.log10(
                    (1.0 + z) / (1.0 + self.pivot_of("logMc"))))
            except OverflowError:  # absurd exponent; rejected downstream
                out["Mc"] = math.inf
        if self.sigma_duty:
            # None: the published line (no f_duty given). Always returned, as
            # the model keeps the value of the previous call otherwise.
            out[SIGMA_DUTY] = out["Mload"] = None
            if out["sigma_UV"] is None:
                out[SIGMA_DUTY] = lookup(SIGMA_DUTY)
                out["Mload"] = 10.0 ** lookup("logMc_0") * (
                    (1.0 + z) / (1.0 + self.pivot_of("logMc"))
                    ) ** KNEE_VCIRC_EXPONENT
                out["sigma_UV"] = lookup("sigma_UV_0")
                out["dsigma_UV_dlogMh"] = 0.0
        elif out.get("sigma_UV", 0.0) is None:   # sigma_vcirc
            # sigma_UV_0 + s log10(v_c / v_0) as a line in log10 Mh at this z
            s = lookup(SIGMA_VC_SLOPE)
            out["sigma_UV"] = lookup("sigma_UV_0") + 0.5 * s * math.log10(
                (1.0 + z) / (1.0 + self.pivot_of("sigma_UV")))
            out["dsigma_UV_dlogMh"] = s / 3.0
        if self.sigma_anchors:
            out["sigma_UV"], out["dsigma_UV_dlogMh"] = sigma_line_from_anchors(
                out.pop("sigma_UV_Mlo"), out.pop("sigma_UV_Mhi"))
            out = {name: out[name] for name in MODEL_PARAM_NAMES}
        return out

    @staticmethod
    def is_physical(model_params, sigma_floor=0.0):
        """Whether a per-redshift model parameter dict is physically valid.

        Requires every value to be finite and ``eps0``, ``sigma_UV`` and the
        masses to be strictly positive. In ``fixed_z`` mode the priors normally
        guarantee this; in ``evolution`` mode they do not -- priors act on the
        slopes/offsets, and a linear law can cross zero inside the fitted
        redshift range. A non-positive ``sigma_UV`` does not make the model
        fail: it flips the sign of the error-function argument in ``N_cen``
        and yields a finite but meaningless prediction, so the likelihood
        rejects such points explicitly. With a mass-dependent scatter
        ``sigma_UV`` is its value at the pivot mass, which must be positive;
        the slope ``dsigma_UV_dlogMh`` may take either sign (the model
        makes the scatter tend to 0 where the linear law would cross it).
        With a scatter floor (``sigma_floor`` > 0, the model's ``sigma_min``)
        the model scatter is positive whatever ``sigma_UV``, which may then
        take any sign. The SFE slopes ``a`` and ``b`` must be positive (a
        linear law in z can cross zero; the other forms cannot).

        Parameters
        ----------
        model_params : dict
            Output of :meth:`params_for_redshift`.
        sigma_floor : float, optional
            Floor of the model scatter (default 0: ``sigma_UV`` must be > 0).

        Returns
        -------
        bool
        """
        for value in model_params.values():   # None: an option not in use
            if value is not None and not math.isfinite(value):
                return False
        positive = ("eps0", "Mc", "Mcut", "Msat", "a", "b") + (
            () if sigma_floor > 0 else ("sigma_UV",))
        for name in positive:
            if name in model_params and not model_params[name] > 0:
                return False
        return True

    def __repr__(self):
        if self.mode == "powerlaw":
            anchors = ("" if self.z_lo is None
                       else f", z_lo={self.z_lo:g}, z_hi={self.z_hi:g}")
            own = "".join(f", pivot_{k}={v:g}"
                          for k, v in sorted(self.pivots.items()))
            return (f"ModelParametrization(mode='powerlaw', "
                    f"z_pivot={self.z_pivot:g}{own}{anchors}"
                    + (", sigma_anchors=True" if self.sigma_anchors else "")
                    + (", knee_vcirc=True" if self.knee_vcirc else "")
                    + (", sigma_vcirc=True" if self.sigma_vcirc else "")
                    + (", sigma_duty=True" if self.sigma_duty else "")
                    + ")")
        return (f"ModelParametrization(mode='{self.mode}'"
                + (", sigma_anchors=True" if self.sigma_anchors else "") + ")")
