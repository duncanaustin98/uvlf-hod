"""Mapping from the sampling vector to per-redshift model parameters.

This is the layer that unifies the two redshift regimes behind a single
likelihood. Given the named parameter dictionary produced by a
:class:`~halogal.inference.parameters.ParameterSet`, a
:class:`ModelParametrization` returns, for any redshift, the dictionary of
**model** HOD parameters that :class:`~halogal.model.Observables` consumes
(``eps0, Mc, a, b, sigma_UV, Mcut, Msat, asat`` with *linear* masses in
M_sun).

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
    A parameter with neither coefficient follows the linear law of
    ``"evolution"`` mode (``d_<x>_dz``, ``C_<x>``; by default the published
    values), so some parameters can evolve as power laws while the rest track
    the published evolution or, with a zero slope, stay constant.

    A parameter may instead be given by its values at two anchor redshifts
    ``z_lo < z_hi`` (constructor arguments): ``<x>_zlo`` = A(z_lo) and
    ``<x>_zhi`` = A(z_hi). It is the same power law, through those two points:
    with ``t = ln((1+z)/(1+z_lo)) / ln((1+z_hi)/(1+z_lo))``,
    ``A(z) = A_zlo * (A_zhi / A_zlo)**t``, whose exponent is
    ``ln(A_zhi / A_zlo) / ln((1+z_hi)/(1+z_lo))`` (and, for masses,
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
    ``ln(ratio) / ln((1+z_hi)/(1+z_lo)) <= 0``), and keeps A(z) within
    (0, A_zlo] over the whole range.

The ``log10`` -> linear mass conversion lives **only** here, at the boundary
before the model is called.
"""

import math

from ..config import DEFAULT_HOD_PARAMS, DEFAULT_REDSHIFT_EVOLUTION
from ..models.parametrization import RedshiftParametrization

__all__ = [
    "HOD_PARAM_SPEC",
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


# Canonical specification of the eight HOD parameters.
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
    ("Mcut", "logMcut", True, "d_Mcut_dz", "C_Mcut"),
    ("Msat", "logMsat", True, "d_Msat_dz", "C_Msat"),
    ("asat", "asat", False, "d_asat_dz", "C_asat"),
]

# Sampling names of the parameters sampled in log10 (the masses).
_LOG_SAMPLE_NAMES = {spec[1] for spec in HOD_PARAM_SPEC if spec[2]}

# HOD parameter names understood by Observables / HODModel.update_parameters.
MODEL_PARAM_NAMES = [spec[0] for spec in HOD_PARAM_SPEC]


def fixed_z_param_names():
    """Sampling-space parameter names for ``fixed_z`` mode."""
    return [spec[1] for spec in HOD_PARAM_SPEC]


def evolution_param_names():
    """Sampling-space parameter names for ``evolution`` mode (16 coefficients)."""
    names = []
    for _, _, _, slope_name, offset_name in HOD_PARAM_SPEC:
        names.extend([slope_name, offset_name])
    return names


def powerlaw_param_names():
    """Sampling-space names for ``powerlaw`` mode: ``<x>_0`` (value at the
    pivot redshift) and ``<x>_1`` (exponent of ``1 + z``) per HOD parameter,
    with ``<x>`` the fixed-z sampling name (16 coefficients)."""
    names = []
    for _, sample_name, _, _, _ in HOD_PARAM_SPEC:
        names.extend(_powerlaw_names(sample_name))
    return names


def anchored_param_names():
    """Sampling-space names of the two-anchor form of ``powerlaw`` mode:
    ``<x>_zlo`` and ``<x>_zhi`` (the values at ``z_lo`` and ``z_hi``) per HOD
    parameter (16 names)."""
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
    z_lo, z_hi : float, optional
        Anchor redshifts of the two-anchor form of ``"powerlaw"`` mode
        (``<x>_zlo`` = A(z_lo), ``<x>_zhi`` = A(z_hi)); required, with
        ``z_lo < z_hi``, when any parameter uses that form.
    """

    _VALID_MODES = ("fixed_z", "evolution", "powerlaw")

    def __init__(self, mode, parameter_set=None, use_linear=True, defaults=None,
                 z_pivot=0.0, z_lo=None, z_hi=None):
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"mode must be one of {self._VALID_MODES}, got {mode!r}"
            )
        self.mode = mode
        self.use_linear = use_linear
        self.z_pivot = float(z_pivot)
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
            return (powerlaw_param_names() + anchored_param_names()
                    + ratio_param_names() + evolution_param_names())
        return evolution_param_names()

    def _powerlaw_form(self, sample_name, available):
        """How a parameter evolves in ``powerlaw`` mode: ``"pivot"``
        (``<x>_0``, ``<x>_1``), ``"anchored"`` (``<x>_zlo``, ``<x>_zhi``),
        ``"ratio"`` (``<x>_zlo``, ``<x>_ratio``) or ``None`` (the linear law),
        from the names in ``available`` (names or a dict) or ``defaults``.
        An incomplete or ambiguous set of names is an error."""
        def has(name):
            return name in available or name in self.defaults

        amp, exp = _powerlaw_names(sample_name)
        lo, hi = _anchored_names(sample_name)
        ratio = f"{sample_name}_ratio"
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

    def validate(self, parameter_set):
        """Reject unknown parameter names and unresolvable required names.

        Every name in ``parameter_set`` must be a recognised name for the mode
        (guards against typos), and every required name must be resolvable from
        either the parameter set or ``defaults``.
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
        if self.mode == "powerlaw":
            needed = []
            for _, sample_name, _, slope_name, offset_name in HOD_PARAM_SPEC:
                if self._powerlaw_form(sample_name, provided) is None:
                    needed += [slope_name, offset_name]
        else:
            needed = recognised
        unresolvable = [
            n for n in needed
            if n not in provided and n not in self.defaults
        ]
        if unresolvable:
            raise ValueError(
                f"No value (parameter or default) for: {unresolvable}"
            )
        return True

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
            ``{eps0, Mc, a, b, sigma_UV, Mcut, Msat, asat}`` with masses in
            linear M_sun, ready to pass to :class:`~halogal.model.Observables`.
        """
        def lookup(name):
            if name in named_params:
                return named_params[name]
            return self.defaults[name]

        out = {}
        for model_name, sample_name, is_log, slope_name, offset_name in (
            HOD_PARAM_SPEC
        ):
            form = (self._powerlaw_form(sample_name, named_params)
                    if self.mode == "powerlaw" else None)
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
            elif form == "pivot":
                amp_name, exp_name = _powerlaw_names(sample_name)
                amp, exponent = lookup(amp_name), lookup(exp_name)
                ratio = (1.0 + z) / (1.0 + self.z_pivot)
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
        return out

    @staticmethod
    def is_physical(model_params):
        """Whether a per-redshift model parameter dict is physically valid.

        Requires every value to be finite and ``eps0``, ``sigma_UV`` and the
        masses to be strictly positive. In ``fixed_z`` mode the priors normally
        guarantee this; in ``evolution`` mode they do not -- priors act on the
        slopes/offsets, and a linear law can cross zero inside the fitted
        redshift range. A non-positive ``sigma_UV`` does not make the model
        fail: it flips the sign of the error-function argument in ``N_cen``
        and yields a finite but meaningless prediction, so the likelihood
        rejects such points explicitly.

        Parameters
        ----------
        model_params : dict
            Output of :meth:`params_for_redshift`.

        Returns
        -------
        bool
        """
        for value in model_params.values():
            if not math.isfinite(value):
                return False
        for name in ("eps0", "sigma_UV", "Mc", "Mcut", "Msat"):
            if name in model_params and not model_params[name] > 0:
                return False
        return True

    def __repr__(self):
        if self.mode == "powerlaw":
            anchors = ("" if self.z_lo is None
                       else f", z_lo={self.z_lo:g}, z_hi={self.z_hi:g}")
            return (f"ModelParametrization(mode='powerlaw', "
                    f"z_pivot={self.z_pivot:g}{anchors})")
        return f"ModelParametrization(mode='{self.mode}')"
