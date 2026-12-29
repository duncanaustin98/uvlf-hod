#!/usr/bin/env python
"""Fit the UVHOD model to the EPOCHS-v2 UVLF at a single redshift.

By default the model has no satellites (centrals only; ``--satellites`` to
include them, see below) and the free parameters are ``eps0, a, sigma_UV``.
The characteristic mass ``logMc`` and the high-mass slope ``b`` (and, with
``--satellites``, the satellite HOD ``logMcut, logMsat, asat``) are held
fixed, at their Shuntov+2025 values: the linear redshift evolution
(``halogal.config.DEFAULT_REDSHIFT_EVOLUTION``) evaluated at the fit
redshift. On the command line (all repeatable):
    --fix NAME          fix NAME at its Shuntov+25 value
    --fix NAME=VALUE    fix NAME at VALUE (masses in log10), e.g. asat=0.8
    --free NAME         fit NAME although it is fixed by default, e.g.
                        ``--free logMc`` for the eps0, logMc, a, sigma_UV fit
    --shuntov z7.3      take the Shuntov+25 values from their z~7.3 bin
                        (Table 2 posterior medians) instead of the redshift
                        evolution; also z4.3, z5.4 (default: evo)

Dust (``--dust``, see :data:`DUST_CHOICES` and ``halogal.dust``):
    --dust bouwens14    Bouwens+14 beta-M_UV (sigma_beta = 0.34) with the
                        Meurer+99 A_UV-beta relation (the halogal default
                        dust)
    --dust epochs       EPOCHS Paper-1 beta-M_UV fits (beta(M_UV=-19),
                        dbeta/dM_UV and sigma_beta linear in z about z = 7),
                        with Meurer+99
    --dust b14epochs    Bouwens+14 + EPOCHS Paper-1, with Meurer+99
                        (SwitchZBetaMUV.bouwens14_epochs(z_switch=7)): at
                        z < 7 the Bouwens+14 relation (as --dust bouwens14);
                        at z >= 7 the Bouwens+14 z = 7 slope dbeta/dM_UV =
                        -0.20 (a straight line, no faint-end flattening)
                        through the Paper-1 beta(M_UV=-19, z), with the
                        Paper-1 sigma_beta(z) (held constant above z = 13.5).
                        The default; ``--dust default`` is an alias. Until
                        2026-12-16 the same law switched at z = 8 (with the
                        z = 8 slope, -0.15): that is now --dust b14epochsz8,
                        and run folders named ``dust=b14epochs`` from before
                        then (without ``_sigmaMin=``) used it
    --dust b14epochsz8  the b14epochs law switching at z = 8 (Bouwens+14
                        z = 8 slope, -0.15, from z = 8); the default before
                        2026-12-16
    --dust none         no dust
    --dust-C0 C0, --dust-C1 C1
                        the A_UV-beta relation A_UV = max(0, C0 + C1 beta) of
                        any of these laws but none, in place of Meurer+99's
                        C0 = 4.43, C1 = 1.99 (either one alone leaves the
                        other at Meurer+99). The intrinsic, dust-free slope
                        is beta = -C0/C1. Adds ``_C0=<C0>_C1=<C1>`` to the
                        dust name in the folder, unless both are Meurer+99's
Satellites are off by default (``--no-satellites``, centrals only): the
satellite HOD (``logMcut``, ``logMsat``, ``asat``) is dropped from the model
and the fit (they cannot be given to ``--fix`` / ``--free``), so the UVLF,
bias and every plot are those of centrals. ``--satellites`` includes them,
with the satellite HOD fixed at its Shuntov+25 values unless freed. With
those values satellites barely change the UVLF (at z = 7 they are ~10% of
the abundance at M_UV = -23 and <0.5% fainter than -21). Centrals-only runs
go in ``..._nosat`` folders and record ``"satellites": false`` in the run
settings; runs with satellites have neither, as before this option.

Scatter (``--sigma-mh``): by default sigma_UV, the scatter in M_UV at fixed
halo mass, is a constant (as in Shuntov+25). ``--sigma-mh`` makes it linear
in log halo mass,
    sigma_UV(Mh) = sigma_UV + dsigma_UV_dlogMh * log10(Mh / 10^10.5 Msun),
smoothed by a softplus, s + w ln(1 + exp((sigma_lin - s) / w)) with w =
halogal.config.SIGMA_SOFTPLUS_WIDTH (0.05 mag), so that it bends towards the
floor s = ``--sigma-min`` (default 0.3 mag, SIGMA_MIN) instead of crossing
it (it equals the line wherever that is >> s + w).
The floor applies to a constant sigma_UV too (passed through the same
softplus), so the scatter in M_UV at fixed halo mass never falls below
0.3 mag, approaching it smoothly. ``--sigma-min 0`` removes it (runs before
2026-12-16, which had none: the scatter then tends to 0 with a slope, and
a constant one is used as it is). A floor is recorded as ``"sigma_min"`` in
the run settings and adds ``_sigmaMin=<s>`` to the folder name, and it is
the lower bound of the flat prior on every scatter value, Uniform(s, 10)
(Uniform(1e-3, 10) with no floor; ``--sigma-prior`` overrides both).
``sigma_UV`` is then the scatter at Mh = 10^10.5 Msun (the pivot,
halogal.config.SIGMA_LOGMH_PIVOT) and the slope
``dsigma_UV_dlogMh`` (mag/dex, flat prior in PRIORS) is fitted too, unless
fixed with ``--fix dsigma_UV_dlogMh=VALUE``. With ``--joint`` the scatter
by default (``--sigma-evolution linear``) evolves linearly in 1 + z at
fixed halo mass, with a slope constant in z:
    sigma_UV(Mh, z) = sigma_UV_0 + dsigma_UV_dlogMh_0 * log10(Mh / 10^10.5)
                      + sigma_UV_d1pz * [(1 + z) / (1 + z_p) - 1],
sampling ``sigma_UV_0`` = sigma_UV(10^10.5 Msun, z_p) (sigma_UV prior),
``sigma_UV_d1pz`` (SIGMA_D1PZ_PRIOR, mag) and ``dsigma_UV_dlogMh_0``
(its exponent ``dsigma_UV_dlogMh_1`` fixed at 0); ``--no-evolve sigma_UV``
makes sigma_UV(Mh) the same at every z. ``--sigma-evolution powerlaw``
gives both their own power law in (1 + z) instead (``sigma_UV_0``,
``sigma_UV_1``, ``dsigma_UV_dlogMh_0``, ``dsigma_UV_dlogMh_1``).
``--sigma-evolution vcirc`` makes the scatter depend on halo circular
velocity alone (v_c ~ Mh**(1/3) (1 + z)**(1/2)), with no evolution parameter:
    sigma_UV(Mh, z) = sigma_UV_0 + dsigma_UV_dlogvc * log10(v_c / v_0),
    log10(v_c / v_0) = 1/3 log10(Mh / 10^10.5) + 1/2 log10((1 + z) / 8),
``sigma_UV_0`` being its value at v_0, i.e. at 10^10.5 Msun and z = 7
(whatever z_p), and ``dsigma_UV_dlogvc`` (SIGMA_VC_SLOPE_PRIOR, mag per dex of
v_c) three times the slope per dex of halo mass; its folders get
``_sigma=vcirc``.
``--sigma-evolution log1pz`` makes the scatter linear in log10(1 + z) at fixed
halo mass, with a mass slope constant in z:
    sigma_UV(Mh, z) = sigma_UV_0 + dsigma_UV_dlogMh_0 * log10(Mh / 10^10.5)
                      + dsigma_UV_dlog1pz * log10((1 + z) / 8),
with ``sigma_UV_0`` at 10^10.5 Msun and z = 7 (whatever z_p) and
SIGMA_Z_SLOPE_PRIOR on ``dsigma_UV_dlog1pz``; folders get ``_sigma=log1pz``.
A scatter set by v_c alone has dsigma_UV_dlog1pz = 3/2 dsigma_UV_dlogMh.
``--sigma-evolution duty`` (only with ``--Mc-evolution vcirc``) derives the
scatter from the feedback that sets the knee, in quadrature with a constant
``sigma_UV_0``
fixed at ``--sigma-uv0`` (default 0.3 mag; ``free``: fitted, with prior
Uniform(0, 10) unless ``--sigma-prior``), with the duty cycle ``f_duty`` = p
fitted (F_DUTY_PRIOR; p and 1 - p are equivalent), or fixed with ``--f-duty P``
(0.5 gives the largest scatter for a given dM_UV):
    sigma_UV(Mh, z)**2 = sigma_UV_0**2 + dM_UV**2 * p (1 - p),
    dM_UV = 2.5 log10(1 + eta),
    eta = (v_c / v_0)**(-3 a(z)) = (Mh / Mc7)**(-a) * [(1 + z) / 8]**(-3a/2),
for Mh below the knee Mc(z), and eta = 0 (sigma_UV = sigma_UV_0) above it,
eta being the mass loading, the inverse of the low-mass SFE (a: its slope),
and v_0 the circular velocity of the knee at z = 7 (Mc7 = 10^11.8 Msun, see
``--Mc-fixed``). The floor ``--sigma-min`` still applies; folders get
``_sigma=duty``, and ``_fduty=<p>``, ``_sigmaUV0=<s>`` if those are fixed.
Folders of the linear form get ``_linear=sigma_UV``. Without ``--sigma-mh``
the slope is left out of the fit, the folders and the run settings
altogether, so earlier runs resume as before; ``--sigma-mh`` runs go in
``..._sigmaMh`` folders and record ``"sigma_mh"`` in their run settings.

``--sigma-mh anchors`` gives the same line through its values at two halo
masses instead of a value and a slope (a slope is hard to put a prior on):
``sigma_UV_Mlo`` = sigma_UV(10^9.5 Msun) and ``sigma_UV_Mhi`` =
sigma_UV(10^11.5 Msun) (halogal.config.SIGMA_ANCHOR_LOGMH), each with the
flat prior of sigma_UV, joined by a straight line in sigma_UV-log10 Mh
(extrapolated beyond them, and softplus-smoothed as above). ``sigma_UV`` and
``dsigma_UV_dlogMh`` are then not fitted (they follow from the two anchors).
With ``--joint`` the whole sigma_UV(Mh) has a single redshift dependence:
    sigma_UV(Mh, z) = sigma_UV(Mh, z_p) * ((1 + z) / (1 + z_p))**sigma_UV_1,
i.e. the anchors are sampled at z_p (``sigma_UV_Mlo_0``, ``sigma_UV_Mhi_0``,
each with the sigma_UV prior) and share one exponent ``sigma_UV_1``
(EXPONENT_PRIOR), so the line keeps its shape and only its normalisation
evolves. ``--no-evolve sigma_UV`` makes it constant in z. These runs go in
``..._sigmaMh=anchors`` folders. A flat prior on the anchors at z_p does not
bound sigma_UV at other z; ``--sigma-evolution anchored`` instead gives each
anchor through its values at the lowest and highest fitted z
(``sigma_UV_Mlo_zlo``, ``sigma_UV_Mlo_zhi``, ``sigma_UV_Mhi_zlo``,
``sigma_UV_Mhi_zhi``, each with the sigma_UV prior; folders
``..._anchored=...+sigma_UV_Mlo+sigma_UV_Mhi``), a power law in z through
them as for a, so sigma_UV(Mh, z) stays inside the prior for every
10^9.5 <= Mh <= 10^11.5 Msun and z_lo <= z <= z_hi.

``--sigma-prior LO HI`` replaces the Uniform(1e-3, 10) prior of every
scatter value (sigma_UV, or the anchors) with Uniform(LO, HI), e.g. a
literature range sigma_UV in [0, 1.5] with ``--sigma-prior 1e-3 1.5``
(folders ``..._sigmaPrior=0.001-1.5``):

    python examples/fit_uvlf.py --z all --joint --sigma-mh anchors \\
        --sigma-evolution anchored --sigma-prior 1e-3 1.5

    python examples/fit_uvlf.py --z 7 --sigma-mh                   # sigma(Mh)
    python examples/fit_uvlf.py --z all --joint --sigma-mh         # sigma(Mh, z)
    python examples/fit_uvlf.py --z 7 --sigma-mh anchors           # 2 masses
    python examples/fit_uvlf.py --z all --joint --sigma-mh anchors

``--tvir-min [T]`` (K; 1e4, the atomic-cooling limit, if no value is given)
leaves haloes below that virial temperature without galaxies. Otherwise the
model puts a galaxy in every halo down to 10^6 Msun, and a scatter rising
steeply towards low mass can fill the UVLF with those. The minimum halo mass
is a fixed circular velocity (~17 km/s for 1e4 K), so it falls with z as
(1 + z)**(-3/2): ~1.3e8 Msun at z = 7 for 1e4 K. It is printed for every
fitted z, recorded as ``"tvir_min"`` in the run settings and adds
``_TvirMin=<T>`` to the folder name. Default: no limit, as in earlier runs.

The dust choice is part of the output folder name (``..._dust=<choice>``) and of
the run settings stored with the chain, so fits with different dust are
never mixed. Folders without ``_dust=`` predate this option: their chains
used the earlier dust formula (not clipped at the intrinsic beta), so they
are not resumed or re-plotted with the current dust models.

Walkers move with emcee's differential-evolution proposals by default
(``--moves de``: 80% DEMove + 20% DESnookerMove), which explore correlated
posteriors much faster than the default stretch move (``--moves stretch``).

Walkers of a new chain start from draws from the priors (``--init prior``,
the default), or from a Gaussian ball about the Shuntov+25 values
(``--init fiducial``, fractional width ``--init-scatter``, default 1e-3).

The data are the fiducial EPOCHS-v2 (Austin+2026) UVLF from
``examples/austin26_data``. Its asymmetric errors enter through a split-normal
likelihood (``Dataset.uvlf(sigma_low=..., sigma_upp=...)``). By default only
bins with M_UV <= -18 are fitted, as in the EPOCHS-v2 fiducial HOD fits.

The model is averaged over each 0.5 mag data bin (``dMUV=BIN_WIDTH``), which
is what the binned 1/Vmax UVLF measures. Unlike the galfind-based EPOCHS-v2
fitters, the width is not inferred from adjacent points: empty bins are dropped,
so at z=7 and z=10 that difference is 1 mag.

``--lit`` also fits literature UVLFs (``examples/literature_data.py``): with
no names, the defaults of each bin (z=7: the bright-end Bowler+17,
Varadaraj+23 and Varadaraj+26), or ``--lit Bowler+17 Varadaraj+26`` for chosen
sets. Each set is its own dataset, with the model averaged over its own bin
widths; the M_UV cut applies to it too. These ground-based samples share
VISTA imaging, so they are not fully independent of each other. Runs with
literature go under a folder named after the data, e.g.
``examples/outputs/EPOCHS_DR2+Bowler17+Varadaraj23+Varadaraj26_UVLF/``
instead of ``EPOCHS_DR2_UVLF/`` (same layout below it), and params.h5 stores the fitted points (group ``literature``). The UVLF plot
shows them, with their residuals and in the chi^2.

Joint fits can also fit literature UVLFs beyond the EPOCHS-v2 redshifts,
each with an option of its own (never a default), at all its redshifts or
only at those given (``--bouwens21 4 5 6``):

    --bouwens21    Bouwens+21 HST UVLF, z ~ 2-10 (Table 4 of Bouwens et al.
                   2021)
    --bowler15     Bowler+15 UltraVISTA + UDS bright end, z ~ 5.9
    --stefanon19   Stefanon+19 UltraVISTA bright end, z ~ 8, 9
    --bowler20     Bowler+20 UltraVISTA + VIDEO bright end, z ~ 8, 9

Their redshifts within 0.5 of a fitted EPOCHS-v2 bin (7-12.5) are fitted in
that bin, like a ``--lit`` set; the others become bins of their own (one
per 0.5 in z: Bowler+15's z = 5.9 joins Bouwens+21's z ~ 6 bin), fitted to
literature data only. The pivot ``--z-pivot`` then defaults to the lowest
fitted redshift (z_p = 2 with all of Bouwens+21) rather than 7, and the
anchored parameters (Mc, a, b) are given at the lowest and highest fitted z
(e.g. 2 and 12.5). The M_UV cut applies to them too. Runs go under
``EPOCHS_DR2+Bouwens21[+...]_UVLF`` in folders ``z=2+3+...+12.5``:

    python examples/fit_uvlf.py --z all --joint --lit --bouwens21 --bowler15 \
        --stefanon19 --bowler20 --free logMc --free b

Usage (run as a script so multiprocessing works):

    python examples/fit_uvlf.py --z 7
    python examples/fit_uvlf.py --z 9 --processes 8 --nsteps 40000
    python examples/fit_uvlf.py --z 7 8 9 --processes 8     # one after another
    python examples/fit_uvlf.py --z all --processes 8       # every bin

    python examples/fit_uvlf.py --z all --joint --processes 8   # jointly
    python examples/fit_uvlf.py --z all --joint --no-evolve sigma_UV
    python examples/fit_uvlf.py --z 7 --lit --processes 8   # + bright end
    python examples/fit_uvlf.py --z all --joint --sampler dynesty --processes 16

``--joint`` with a single bin runs the ordinary single-z fit (no evolution).

Joint fit (``--joint``, two or more bins): all bins are fitted at once.
With ``--evolution linear`` (opt-in; the default is ``--evolution
powerlaw``, below) eps0, Mc and sigma_UV, when they evolve, are linear in
1 + z about ``--z-pivot`` z_p (default 7, the lowest bin):
    A(z) = A(z_p) + A_d1pz [(1 + z) / (1 + z_p) - 1],
in log10 for eps0 and the masses (log10 eps0(z) = log10 eps0(z_p) +
eps0_d1pz [(1+z)/(1+z_p) - 1]; log10 Mc(z) = 11.8 + logMc_d1pz [(1+z)/8 - 1]
with ``--Mc-evolution fixed``), in the value for sigma_UV. The sampled
coefficients are ``<x>_0`` = A(z_p), with the single-z prior of A (PRIORS),
and ``<x>_d1pz`` = dA/d[(1+z)/(1+z_p)] ~ D1PZ_PRIOR (flat in [-10, 10]: the
change of A from z_p to where 1 + z has doubled, e.g. 0.69 of it from z = 7
to 12.5; ``--d1pz-prior LO HI`` for another range); ``--no-evolve NAME`` fixes
``<x>_d1pz`` at 0. The scatter's mass slope (``--sigma-mh``) is constant in
z. The SFE slopes keep their anchored forms (below): ``a`` through a(z_lo)
and a(z_hi) (``--a-evolution anchored``), ``b`` through b(z_lo) and
b(z_hi)/b(z_lo) (``--slope-evolution ratio``; ``--slope-evolution linear``
gives b the linear form of the rest). Folders get ``_evo=linear``, e.g.
``..._evo=linear_anchored=a_ratio=b_logMcz7=11.8``. The likelihood is -inf
wherever eps0, a, b or a mass would be non-positive at a fitted z, and a
sigma_UV line below the --sigma-min floor is held near it.

By default (``--evolution powerlaw``; folders without ``_evo=linear``)
each free parameter A evolves as a power law normalised at z_p:
    A(z) = A(z_p) * ((1 + z) / (1 + z_p))**A_1
and, for the masses, log10 M(z) = log10 M(z_p) + logM_1 log10((1+z)/(1+z_p)).
The sampled coefficients are ``<x>_0`` = A(z_p), with the single-z prior of
A (PRIORS), and ``<x>_1`` = the exponent, with EXPONENT_PRIOR (flat in
[-10, 10]; ``--exponent-prior LO HI`` for another range, e.g. ``-5 5`` to
resume or rebuild runs made before the default was widened, as the prior is
part of the run settings). ``--no-evolve NAME`` keeps a free parameter constant in z (its
exponent fixed at 0).
The SFE slopes ``a`` and ``b``, when free, are by default given instead
through their values at the lowest and highest fitted redshift, z_lo and
z_hi: the same power law, through those two points,
    A(z) = A(z_lo) * [A(z_hi) / A(z_lo)]**t,
    t = log10((1+z)/(1+z_lo)) / log10((1+z_hi)/(1+z_lo)),
i.e. exponent log10(A(z_hi)/A(z_lo)) / log10((1+z_hi)/(1+z_lo)).
    a (``--a-evolution anchored``, the default): ``a_zlo`` = a(z_lo) and
       ``a_zhi`` = a(z_hi), each with the single-z prior of a.
    b (``--slope-evolution ratio``, the default): ``b_zlo``, with the
       single-z prior of b, and the ratio ``b_ratio`` = b(z_hi) / b(z_lo) ~
       Uniform(0, 1) (RATIO_PRIOR), so the high-mass suppression (feedback)
       can only weaken with z.
Being monotonic, the law keeps each slope inside its physical prior
(0.01 <= a <= 1.5, 0.01 <= b < 1.14, see PRIORS) at every z between z_lo
and z_hi, not only at the fitted bins. These runs go in
``..._anchored=a_ratio=b`` folders. ``--a-evolution pivot`` gives a the
(a(z_p), exponent a_1) form of the other parameters instead;
``--slope-evolution anchored`` gives b the form of a (``b_zlo``, ``b_zhi``:
no direction imposed), and ``--slope-evolution pivot`` both slopes the
(A(z_p), exponent) form, as in runs before 2026-11-30.
The characteristic mass, when free (``--free logMc``), is by default
(``--Mc-evolution fixed``, since 2026-12-16) held at log10 Mc = 11.8 at
z = 7 (``--Mc-fixed``; MC_FIXED_Z, whatever z_p) and evolves as
Mc(z) = Mc(7) [(1+z)/8]**logMc_1, only the exponent ``logMc_1`` ~
EXPONENT_PRIOR being sampled (folders ``..._logMcz7=11.8``); with
``--no-evolve logMc`` Mc is held at 11.8 at every z (the exponent fixed at
0), where earlier runs had a free constant Mc.
``--Mc-evolution anchored`` gives it through ``logMc_zlo`` and ``logMc_zhi``
= log10 Mc at z_lo and z_hi, each with the single-z prior of logMc (runs from
2026-12-02 to 2026-12-16, folders ``..._anchored=logMc+a...``), and
``--Mc-evolution pivot`` the free (logMc at z_p, exponent) form of runs
before 2026-12-02. ``--Mc-evolution vcirc`` samples nothing of Mc: its
exponent follows from the low-mass SFE,
    Mc(z) = Mc(7) [(1+z)/8]**gamma,  gamma = eps0_1 / a - 3/2,
with log10 Mc(7) = 11.8 (``--Mc-fixed``) as in ``fixed``. This is feedback set
by the circular velocity: below the knee eps ~ eps0 (Mh/Mc)**a, and with
v_c ~ Mh**(1/3) (1+z)**(1/2) this is a function of v_c alone, ~ v_c**(3a),
only for that gamma. If a evolves, a(z) enters gamma at each z. eps0 must be
free; with ``--no-evolve eps0``, gamma = -3/2 (a knee at fixed v_c) whatever a.
It needs ``--free logMc`` and power-law evolution (folders
``..._logMcz7=11.8_Mc=vcirc``):

    python examples/fit_uvlf.py --z all --joint --free logMc --free b \\
        --sigma-mh --Mc-evolution vcirc --no-evolve b --no-evolve sigma_UV

Fixed parameters follow the Shuntov+25 linear evolution
(``--shuntov evo``), or are constant in z (a ``--shuntov`` bin, or
``--fix NAME=VALUE``). Outputs go to ``<data>_UVLF/joint_powerlaw/
fixed=..._shuntov25_<shuntov>_dust=<dust>[_const=<no-evolve names>]/z=7+8+...[_n]/``:
chain.h5, params.h5 (with ``model``, ``z_pivot`` and the redshift of every
fitted point), convergence.log/.pdf, corner.pdf (red: a power-law
approximation of Shuntov+25 over the fitted z), params_vs_z.pdf (each
evolving parameter against z, with the total chi^2), combined_z.pdf (every
bin overlaid, coloured by z: UVLF with data, SFE, M_UV-Mhalo and bias) and,
per bin, ``z=<z>/``
with the single-z UVLF, SFE, M_UV-Mhalo and bias plots (chi^2 there is per
bin over all its points, as the free parameters are shared).

With several redshifts and no ``--joint``, the bins are fitted in turn, each
in its own folder as for a single run. Ctrl-C or kill writes the fit and plots of the bin being
sampled, skips the rest and exits with status 130; re-running the same command
resumes that bin, and bins already converged (or at the --nsteps cap) are only
re-plotted, not re-sampled.

By default the chain runs until the emcee autocorrelation criterion is met
(chain > 50 tau, tau stable to 1%), with ``--nsteps`` as a cap on the TOTAL
steps per walker. Pass ``--no-converge`` to run to exactly ``--nsteps`` total
steps instead.

The chain is checkpointed to ``<outdir>/chain.h5``, and re-running the
same command resumes it (delete the file to start afresh). The checkpoint
stores the settings defining the posterior (z, M_UV cut, bin width, HMF grid,
walkers, priors, fixed values, the full dust model and a hash of the fitted
data). A resume with
different settings, or different fitted data (stored in ``params.h5``), goes
to a new ``z=<z>_2``, ``_3``, ... folder, so two posteriors are never mixed. Re-running
on a checkpoint that has already converged, or that is at the ``--nsteps``
cap, re-makes the fit without sampling; the plots of a converged chain are
only remade if any is missing, or with ``--replot``.

Outputs go to
``examples/outputs/EPOCHS_DR2_UVLF/fixed=<p1>+<p2>+..._shuntov25_<shuntov>_dust=<dust>/z=<z>/``
(``EPOCHS_DR2+<sets>_UVLF`` with ``--lit``), which git ignores: one folder per fixed set, named from the fixed parameter
names, the ``--shuntov`` source of their values, the dust and, for
centrals-only fits, ``_nosat`` (default
``fixed=logMc+b_shuntov25_evo_dust=bouwens14_nosat``; with ``--shuntov z7.3``,
``..._shuntov25_z7.3_...``; with ``--satellites``,
``fixed=logMc+b+logMcut+logMsat+asat_shuntov25_evo_dust=bouwens14``). Each run records its fixed values (and
whether they are Shuntov+25 or ``--fix`` values) and its priors in
``z=<z>/params.h5``. On every run the folder is chosen by checking
``fixed=...``, then ``fixed=..._2``, ``_3``, ... and taking the first whose
records match this run's fixed values and priors (for another z: the same
priors and fixing method, as the Shuntov+25 values evolve with z). If none
matches, the next unused suffix starts a new run. Each redshift then gets its
own ``z=<z>`` subfolder (e.g. ``z=7``, ``z=12.5``). ``--outdir`` gives the
run folder directly and skips this search. Files in the run folder:
    chain.h5                 emcee checkpoint: the full chain, from which
                             every fit is rebuilt
    corner.pdf               posterior corner plot (Shuntov+25 values marked)
    uvlf_residuals.pdf       data + model (median, 16-84%), and
                             log10(Phi_obs / Phi_model) with reduced chi^2
                             and p-value
    sfe_mhalo.pdf            star-formation efficiency eps(Mh) (median,
                             16-84%), with the halo masses the fitted M_UV
                             bins map onto
    muv_mhalo.pdf            mean M_UV(Mh) of centrals (median, 16-84%,
                             +-sigma_UV scatter), with the fitted M_UV bins
    auv_mhalo.pdf            dust attenuation A_UV(Mh) of the mean central
                             (median, 16-84%), with the halo masses the
                             fitted M_UV bins map onto (only if the fitted
                             model has dust)
    galaxy_bias.pdf          galaxy bias b_g in M_UV bins and of cumulative
                             M_UV < M_UV,thresh samples (median, 16-84%),
                             with Shuntov+25's published model values
    convergence.pdf         autocorrelation time vs chain length against the
                             N/50 criterion, plus walker traces
    params.h5                fixed values and their method (Shuntov+25 or
                             --fix), the priors of the free parameters, the
                             number of walkers, the starting walker
                             positions (walker_start) and the fitted data
                             points (data)
    convergence.log          one row per convergence check (every
                             ``--check-every`` steps): tau per parameter,
                             N/(50 tau_max), max dtau/tau, converged

The fit (posterior summary, reduced chi^2 and p-value) and
then the plots are written when the run finishes, or when it is stopped with
Ctrl-C or ``kill <pid>`` (SIGTERM, also sent by SLURM at walltime). In that
case they use the chain saved so far.

Nested sampling (``--sampler dynesty``) replaces emcee by dynesty's static
nested sampler (``--nlive`` live points, ``--ns-bound``, ``--ns-sample``,
and ``--ns-slices`` slice steps per new point for ``rslice`` / ``slice``),
run until the remaining evidence is below ``--dlogz`` (default 0.1). It gives
the Bayesian evidence ln Z as well as the posterior, and its runs go in a
separate tree, ``examples/outputs/dynesty/<data>_UVLF/`` (otherwise laid out
as above, per-z and ``joint_powerlaw``), so they never share a folder with
emcee chains. The
sampler state is checkpointed every ``--checkpoint-every`` seconds (default
60) to ``dynesty_checkpoint.pkl``, written atomically: after Ctrl-C, ``kill``
(SIGTERM, also sent by SLURM at walltime) or ``kill -9``, re-running the same
command resumes from the last checkpoint rather than starting again.
``nested_state.json`` holds the run settings (a resume with different ones is
refused, or goes to a new ``_n`` folder), whether the run is complete, ln Z
and its error. A finished run also writes ``nested_results.pkl`` (dynesty
Results), ``posterior.npz`` (equal-weight samples and ln Z, readable without
dynesty), the usual plots from the equal-weight posterior, and
``nested_run.pdf`` (dynesty's run plot) instead of ``convergence.pdf``. An
interrupted run (Ctrl-C, ``kill``) still writes the fit and plots, as emcee
does, from the provisional posterior at its last checkpoint (live points
added to the dead points, as dynesty does when a run stops); the corner plot
is marked INTERRUPTED with the remaining dlogz, and no posterior.npz or
nested_results.pkl is written until the run finishes.

Every fit discards burn-in and thins as galfind's ``MCMC_Fitter`` does: with
tau the largest autocorrelation time (N/50 if emcee cannot yet estimate it
reliably), the first 2 tau steps of each walker are dropped and the rest
thinned by tau/2. The corner plot reports N_walkers, N_steps and
N_steps / (50 tau_max), with tau_max emcee's estimate (no fallback). ``kill -9`` cannot be caught: re-run the command to resume and finish.
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples"))

from halogal.inference import (  # noqa: E402
    Parameter, ParameterSet, Uniform, Normal,
    ModelParametrization, Dataset, GaussianLikelihood, EmceeSampler,
    DynestySampler,
)
from halogal.inference.parametrization import (  # noqa: E402
    HOD_PARAM_SPEC, LINEAR_IN_LOG10, SIGMA_DUTY, SIGMA_VC_SLOPE,
    SIGMA_Z_SLOPE, sigma_line_at)
from halogal.config import (DUST_C0, DUST_C1, SIGMA_ANCHOR_LOGMH,  # noqa: E402
                            SIGMA_LOGMH_PIVOT)
from halogal.dust import (DEFAULT_DUST, BetaDust, LinearBetaMUV,  # noqa: E402
                          NoDust, SwitchZBetaMUV, resolve_dust)
from halogal.luminosity import MUV_from_SFR  # noqa: E402
from halogal.model import (HODModel, Observables,  # noqa: E402
                           duty_cycle_scatter)
from literature_data import (  # noqa: E402
    DEFAULT_LITERATURE, LITERATURE, literature_redshifts, literature_tag,
    load_literature_uvlf)
from austin26_data import (  # noqa: E402
    BIN_WIDTH, DATA_FILE, REDSHIFTS, ZBIN_EDGES, load_austin26_uvlf)


# Free parameters (sampling space) and their priors.
# Flat priors for every parameter but logMc, used whenever it is free. Those fixed by
# default (FIXED_SHUNTOV) are only sampled when freed with ``--free``; their
# ranges are wide and cover the Shuntov+25 values at all EPOCHS-v2 redshifts
# (b 0.22-0.55, logMcut 10.9-15.6, logMsat 12.8-13.1, asat 0.84-1.06).
# logMc has a Gaussian prior, Normal(11.5, 0.5), since 2026-12-02 (in joint
# fits on each of logMc_zlo and logMc_zhi, or on logMc_0). Before that it
# was flat: Uniform(10, 14) until 2026-11-29, when the posteriors piled up
# against its lower edge, then Uniform(8, 14). Runs record their priors in
# their settings, so resume or rebuild them with --logMc-prior 8 14 (or
# 10 14), which gives the flat prior.
#
# SFE slopes, eps ~ Mh^a below Mc and ~ Mh^-b above (physical bounds; both
# were Uniform(0, 2) until 2026-11-30, and runs made with that prior record
# it in their settings, so they are not resumed by the current defaults):
#   a > 0      eps peaks at Mc (otherwise Mc is meaningless and degenerate
#              with eps0): dwarfs are less efficient than L* galaxies.
#              (energy-driven SN winds give a = 2/3, momentum-driven 1/3.)
#   a <= 1.5   no steeper than low-z abundance matching of dwarfs.
#   b > 0      eps turns over above Mc.
#   b < 1.14   SFR = f_b eps dMh/dt ~ Mh^(1.14 - b) (dMh/dt ~ Mh^1.14 in
#              HODModel.halo_accretion_rate) still rises with Mh: no
#              quenched centrals.
# Both lower limits are 0.01 rather than 0 (SLOPE_MIN): a slope of exactly
# 0 gives no power law in z through it (joint fits), and a turnover that
# flat is indistinguishable from none.
# In joint fits the slopes are given through their values at the lowest
# and highest fitted redshift (a at both, each with this prior; b at the
# lowest, with this prior, and the ratio b(z_hi)/b(z_lo) in (0, 1]), so
# they stay inside these priors at every z in between.
SLOPE_MIN = 0.01
SLOPE_B_MAX = 1.14
PRIORS = {
    "eps0": Uniform(1e-6, 100.0),
    "logMc": Normal(11.5, 0.5),
    "a": Uniform(SLOPE_MIN, 1.5),
    "b": Uniform(SLOPE_MIN, SLOPE_B_MAX),
    # sigma_UV and the anchors below: Uniform(1e-3, 10) with no scatter floor;
    # with one (--sigma-min s > 0, default 0.3) param_priors raises the lower
    # bound to s, as the model scatter never falls below it
    "sigma_UV": Uniform(1e-3, 10.0),
    # --sigma-mh only: d sigma_UV / d log10 Mh in mag/dex (sigma_UV is then
    # the scatter at Mh = 10^10.5 Msun). +-2 mag/dex changes the scatter by
    # several mag across the ~2 dex of halo mass the UVLF probes.
    "dsigma_UV_dlogMh": Uniform(-2.0, 2.0),
    # --sigma-mh anchors only: sigma_UV at Mh = 10^9.5 and 10^11.5 Msun,
    # with the prior of sigma_UV
    "sigma_UV_Mlo": Uniform(1e-3, 10.0),
    "sigma_UV_Mhi": Uniform(1e-3, 10.0),
    "logMcut": Uniform(7.0, 17.0),
    "logMsat": Uniform(10.0, 16.0),
    "asat": Uniform(0.0, 2.0),
}
# Fixed by default, at their Shuntov+25 values at z. On the command line,
# ``--fix NAME`` fixes NAME at its Shuntov+25 value, ``--fix NAME=VALUE`` at
# VALUE, and ``--free NAME`` fits a parameter that is fixed by default.
FIXED_SHUNTOV = ("logMc", "b", "logMcut", "logMsat", "asat")

OUTPUT_ROOT = REPO / "examples" / "outputs" / "EPOCHS_DR2_UVLF"


def output_root(lit_names=(), z_tags=None):
    """Output folder named after the fitted data: ``EPOCHS_DR2_UVLF`` (the
    default, :data:`OUTPUT_ROOT`), or with literature sets e.g.
    ``EPOCHS_DR2+Bowler17+Varadaraj23+Varadaraj26_UVLF``. ``z_tags`` maps a
    set fitted at only some of its redshifts to a tag of those, e.g.
    ``{"Bouwens+21": "z2-6"}`` -> ``...+Bouwens21z2-6+...``."""
    if not lit_names:
        return OUTPUT_ROOT
    z_tags = z_tags or {}
    return OUTPUT_ROOT.parent / ("EPOCHS_DR2+" + "+".join(
        literature_tag(n) + z_tags.get(n, "") for n in lit_names) + "_UVLF")


#: Sampling names of the satellite HOD parameters (dropped without --satellites).
SAT_NAMES = ("logMcut", "logMsat", "asat")
#: Halo-mass slope of sigma_UV (dropped without --sigma-mh).
SIGMA_SLOPE = "dsigma_UV_dlogMh"
#: Its slope per dex of v_c, fitted instead with --sigma-evolution vcirc: the
#: prior is that of SIGMA_SLOPE, as v_c ~ Mh^(1/3) makes it 3 times larger.
SIGMA_VC_SLOPE_PRIOR = Uniform(3 * PRIORS[SIGMA_SLOPE].low,
                               3 * PRIORS[SIGMA_SLOPE].high)
#: --sigma-evolution log1pz: change of sigma_UV in mag per dex of 1 + z; +-10
#: is +-2.3 mag between z = 7 and 12.5.
SIGMA_Z_SLOPE_PRIOR = Uniform(-10.0, 10.0)
#: Duty cycle p of --sigma-evolution duty: the scatter ~ sqrt(p (1 - p)) is the
#: same for p and 1 - p, so only one half is sampled.
F_DUTY_PRIOR = Uniform(0.0, 0.5)
#: Default, fixed value in mag of its constant term sigma_UV_0 (--sigma-uv0).
SIGMA_UV0 = 0.3
#: sigma_UV at the two anchor halo masses (only with --sigma-mh anchors,
#: which drops sigma_UV and SIGMA_SLOPE instead).
SIGMA_ANCHORS = ("sigma_UV_Mlo", "sigma_UV_Mhi")
SIGMA_MH_CHOICES = ("slope", "anchors")
#: The pivot mass recorded in the settings of --sigma-mh anchors runs (see
#: sigma_mh_settings): the anchored line is independent of it.
SIGMA_ANCHORS_RECORDED_PIVOT = 10.5
#: Default floor of the scatter, approached smoothly (--sigma-min; the
#: model's ``sigma_min``, see halogal.model.BaseHODModel.scatter): the
#: halogal default. 0 is no floor, as in runs before 2026-12-16.
from halogal.config import SIGMA_MIN  # noqa: E402


def sigma_unused(spec):
    """Scatter parameters left out of the fit for ``spec.sigma_mh``."""
    mode = getattr(spec, "sigma_mh", None)
    if mode == "anchors":
        return ("sigma_UV", SIGMA_SLOPE)
    return SIGMA_ANCHORS + (() if mode == "slope" else (SIGMA_SLOPE,))


class FixedSpec(dict):
    """Fixed parameters ``{name: value or None}`` (see :func:`fixed_spec`).

    ``satellites`` is False for a centrals-only fit (``--no-satellites``):
    the :data:`SAT_NAMES` are then neither fixed nor free, but left out of
    the fit, and the model has no satellites.

    ``sigma_mh`` is the form of a mass-dependent scatter (``--sigma-mh``):
    ``"slope"`` (sigma_UV and :data:`SIGMA_SLOPE`) or ``"anchors"``
    (:data:`SIGMA_ANCHORS`), or None for a constant sigma_UV. The
    parameters of the other forms are left out of the fit
    (:func:`sigma_unused`).
    """
    satellites = True
    sigma_mh = None
    # --sigma-evolution of a joint fit (only used for the plot notes)
    sigma_evolution = None
    # its --f-duty and --sigma-uv0: the fixed values, None if fitted
    f_duty = None
    sigma_uv0 = None
    # (LO, HI) of a --sigma-prior flat prior on the scatter values, or None
    # for the default PRIORS (only used for the folder label)
    sigma_prior = None


def fit_names(spec):
    """Sampling names that take part in the fit (fixed or free)."""
    names = [s[1] for s in HOD_PARAM_SPEC]
    if not getattr(spec, "satellites", True):
        names = [n for n in names if n not in SAT_NAMES]
    unused = sigma_unused(spec)
    return [n for n in names if n not in unused]


def fixed_spec(fix_args=(), free_args=(), satellites=False, sigma_mh=None,
               sigma_prior=None, sigma_min=0.0, tvir_min=0.0):
    """Fixed parameters as ``{name: value or None}``, None = Shuntov+25 at z.

    Starts from :data:`FIXED_SHUNTOV`. Each item of ``fix_args`` is ``NAME``
    (fix at the Shuntov+25 value) or ``NAME=VALUE`` (fix at VALUE; masses in
    log10); each name in ``free_args`` is fitted instead. Ordered as in
    ``HOD_PARAM_SPEC``. With ``satellites=False`` (the default, as on the
    command line) the satellite parameters are left out (a
    :class:`FixedSpec` with ``satellites = False``). The scatter
    parameters not used by ``sigma_mh`` (None: constant sigma_UV, the
    default; ``"slope"``; ``"anchors"``) are left out likewise
    (:func:`sigma_unused`); those used are free unless in ``fix_args``.
    ``sigma_prior`` (``--sigma-prior LO HI``) and ``sigma_min``
    (``--sigma-min``; 0 = no floor, the default here so callers that do not
    give it name folders as before) are recorded on the spec for the folder
    label (:func:`fixed_label`); the prior itself is set by
    :func:`param_priors`, the floor by :func:`model_kwargs`.
    """
    valid = [spec[1] for spec in HOD_PARAM_SPEC]
    spec = {n: None for n in FIXED_SHUNTOV}
    seen = set()
    for item in fix_args:
        name, sep, value = item.partition("=")
        name = name.strip()
        if name not in valid:
            raise SystemExit(f"--fix {item!r}: expected NAME or NAME=VALUE "
                             f"with NAME one of {valid}")
        if name in seen:
            raise SystemExit(f"--fix {name} given more than once")
        seen.add(name)
        if not sep or value.strip().lower() in ("", "shuntov", "shuntov25"):
            spec[name] = None
        else:
            try:
                spec[name] = float(value)
            except ValueError:
                raise SystemExit(f"--fix {item!r}: VALUE must be a number "
                                 "(or omit it for the Shuntov+25 value)")
    for name in free_args:
        if name not in valid:
            raise SystemExit(f"--free {name!r}: NAME must be one of {valid}")
        if name in seen:
            raise SystemExit(f"{name} given to both --fix and --free")
        spec.pop(name, None)
    out = FixedSpec((n, spec[n]) for n in valid if n in spec)
    if not satellites:
        bad = sorted({item.partition("=")[0].strip() for item in fix_args}
                     .union(free_args).intersection(SAT_NAMES))
        if bad:
            raise SystemExit(f"no satellites (the default; --satellites to "
                             f"include them): {', '.join(bad)} cannot be "
                             "fixed or fitted without satellites")
        out = FixedSpec((n, v) for n, v in out.items() if n not in SAT_NAMES)
        out.satellites = False
    if sigma_mh not in (None, *SIGMA_MH_CHOICES):
        raise ValueError(f"sigma_mh must be None or one of {SIGMA_MH_CHOICES}")
    probe = FixedSpec()
    probe.sigma_mh = sigma_mh
    unused = sigma_unused(probe)
    bad = sorted({item.partition("=")[0].strip() for item in fix_args}
                 .union(free_args).intersection(unused))
    if bad:
        raise SystemExit(
            f"{', '.join(bad)}: not part of the "
            + (f"--sigma-mh {sigma_mh}" if sigma_mh else "constant-sigma_UV")
            + " model. Scatter parameters: sigma_UV (constant); sigma_UV, "
            f"{SIGMA_SLOPE} (--sigma-mh slope); {', '.join(SIGMA_ANCHORS)} "
            "(--sigma-mh anchors)")
    satellites_on = out.satellites
    out = FixedSpec((n, v) for n, v in out.items() if n not in unused)
    out.satellites = satellites_on
    out.sigma_mh = sigma_mh
    out.sigma_prior = None if sigma_prior is None else tuple(sigma_prior)
    out.sigma_min = float(sigma_min or 0.0)
    out.tvir_min = float(tvir_min or 0.0)
    return out


def fixed_label(spec, source="evo", dust=None):
    """Folder name:
    ``fixed=<p1>+<p2>+..._shuntov25_<source>_dust=<dust>[_nosat]``.

    The fixed parameter names, then where their Shuntov+25 values come from
    (``--shuntov``: ``evo``, ``z4.3``, ``z5.4`` or ``z7.3``) and the
    ``--dust`` choice, e.g.
    ``fixed=logMc+b+logMcut+logMsat+asat_shuntov25_z7.3_dust=epochs``;
    ``_nosat`` is appended for a centrals-only fit, then ``_sigmaMh`` for a
    mass-dependent sigma_UV (``--sigma-mh``; ``_sigmaMh=anchors`` for
    ``--sigma-mh anchors``). With nothing fixed it is
    ``all_free[_dust=<dust>][_nosat][_sigmaMh...]``: no Shuntov+25 values are
    used, so the source is left out. A ``--sigma-prior LO HI`` adds
    ``_sigmaPrior=<LO>-<HI>``, then a scatter floor ``--sigma-min s > 0``
    ``_sigmaMin=<s>``, and ``--tvir-min T`` ``_TvirMin=<T>``.
    """
    if spec:
        base = "fixed=" + "+".join(spec) + f"_shuntov25_{source}"
    else:
        base = "all_free"
    sigma_prior = getattr(spec, "sigma_prior", None)
    return (base
            + ("" if dust is None else f"_dust={dust}")
            + ("" if getattr(spec, "satellites", True) else "_nosat")
            + {None: "", "slope": "_sigmaMh", "anchors": "_sigmaMh=anchors"}[
                getattr(spec, "sigma_mh", None)]
            + ("" if sigma_prior is None else
               f"_sigmaPrior={sigma_prior[0]:g}-{sigma_prior[1]:g}")
            + (f"_sigmaMin={getattr(spec, 'sigma_min', 0.0):g}"
               if getattr(spec, "sigma_min", 0.0) else "")
            + (f"_TvirMin={spec.tvir_min:g}"
               if getattr(spec, "tvir_min", 0.0) else ""))


def _prior_record(prior):
    for attrs in (("low", "high"), ("mu", "sigma")):
        if all(hasattr(prior, a) for a in attrs):
            return {"type": type(prior).__name__,
                    **{a: float(getattr(prior, a)) for a in attrs}}
    return {"type": type(prior).__name__, "repr": repr(prior)}


def params_record(params, spec, z, source="evo"):
    """JSON-ready record of the fixed values and the priors of a run.

    Each fixed parameter has its ``value``, its ``method`` (``"Shuntov25"``:
    the Shuntov+25 linear evolution at z; ``"Shuntov25_z7.3"`` etc.: that
    Shuntov+25 bin's posterior medians; ``"explicit"``: ``--fix``) and a
    readable ``source``.
    """
    import json

    record = {
        "z": z,
        "masses": "log10(M / Msun)",
        "fixed": {
            p.name: {
                "value": float(p.value),
                "method": (shuntov_method(source) if spec[p.name] is None
                           else "explicit"),
                "source": ("--fix" if spec[p.name] is not None
                           else f"Shuntov+25 linear evolution at z={z:g}"
                           if source == "evo"
                           else f"Shuntov+25 z~{source[1:]} bin "
                                "(Table 2 posterior median)"),
            } for p in params.fixed_params},
        "priors": {p.name: _prior_record(p.prior) for p in params.free},
    }
    return json.loads(json.dumps(record))  # normalise as stored


def write_params(path, record, nwalkers=None):
    """Save a :func:`params_record` to HDF5.

    Layout: file attributes ``z``, ``masses`` and ``nwalkers``; a group
    ``fixed/<name>``
    per fixed parameter with attributes ``value``, ``method``, ``source``;
    a group ``priors/<name>`` per free parameter with attributes ``type`` and
    its limits (``low``/``high`` or ``mu``/``sigma``). Any ``walker_start``
    group (see :func:`write_walker_start`) is kept, since a resumed run does
    not re-create the start.
    """
    import h5py

    with h5py.File(path, "a") as f:
        f.attrs["z"] = record["z"]
        f.attrs["masses"] = record["masses"]
        for key in ("model", "z_pivot", "z_lo", "z_hi"):   # joint fits
            if key in record:
                f.attrs[key] = record[key]
        for key in record:   # joint fits: pivots of their own
            if key.startswith("z_pivot_"):
                f.attrs[key] = record[key]
        if nwalkers is not None:
            f.attrs["nwalkers"] = int(nwalkers)
        for section in ("fixed", "priors"):
            if section in f:
                del f[section]
            grp = f.create_group(section)
            for name, entry in record[section].items():
                sub = grp.create_group(name)
                for key, val in entry.items():
                    sub.attrs[key] = val


def write_walker_start(path, positions, names, method, seed, scatter=None):
    """Save the starting walker positions of a new chain to the params file.

    Group ``walker_start``: dataset ``positions`` (nwalkers, nfree), columns
    in the order of attribute ``names``; attributes ``nwalkers``, ``method``
    (``prior``/``fiducial``), ``seed`` and, for ``fiducial``, ``scatter``.
    Replaces any earlier start (a new chain was begun).
    """
    import h5py

    with h5py.File(path, "a") as f:
        if "walker_start" in f:
            del f["walker_start"]
        grp = f.create_group("walker_start")
        positions = np.asarray(positions, float)
        grp.create_dataset("positions", data=positions)
        grp.attrs["nwalkers"] = positions.shape[0]
        grp.attrs["names"] = list(names)
        grp.attrs["method"] = method
        grp.attrs["seed"] = int(seed)
        if scatter is not None:
            grp.attrs["scatter"] = float(scatter)


def read_params(path):
    """Read a params record written by :func:`write_params`.

    Also reads the ``fixed_params_z<z>.json`` files of earlier versions.
    """
    import json

    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import h5py

    def plain(v):
        v = v.decode() if isinstance(v, bytes) else v
        if isinstance(v, np.ndarray) and v.ndim > 0:   # e.g. a joint fit's z
            return v.tolist()
        return v.item() if hasattr(v, "item") else v

    with h5py.File(path, "r") as f:
        record = {k: plain(v) for k, v in f.attrs.items()}
        for section in ("fixed", "priors"):
            record[section] = {
                name: {k: plain(v) for k, v in f[section][name].attrs.items()}
                for name in f[section]}
    return record


def z_folder(z):
    """Redshift subfolder name, e.g. ``z=7`` or ``z=12.5``."""
    return f"z={z:g}"


def params_files(fixed_dir, z=None):
    """Params records under a ``fixed=...`` folder.

    ``fixed=.../z=<z>/params.h5``, plus the per-z files that earlier versions
    wrote directly in the ``fixed=...`` folder (``params_z<z>.h5``,
    ``fixed_params_z<z>.json``). With ``z``, only that redshift's record.
    """
    if z is not None:
        legacy = f"z{z:g}"
        paths = ([fixed_dir / z_folder(z) / "params.h5"]
                 + sorted(fixed_dir.glob(f"{z_folder(z)}_*/params.h5"))
                 + [fixed_dir / f"params_{legacy}.h5",
                    fixed_dir / f"fixed_params_{legacy}.json"])
        return [p for p in paths if p.exists()][:1]
    return (sorted(fixed_dir.glob("z=*/params.h5"))
            + sorted(fixed_dir.glob("params_z*.h5"))
            + sorted(fixed_dir.glob("fixed_params_z*.json")))


def record_matches(stored, current, same_z):
    """Whether a stored params record is consistent with the current one.

    Always required: identical priors, the same fixed names, and the same
    method per fixed parameter (with identical values for explicit ones).
    For the same z, Shuntov+25 values must also agree; across redshifts they
    legitimately differ, since the Shuntov+25 values evolve with z.
    """
    try:
        if stored["priors"] != current["priors"]:
            return False
        if set(stored["fixed"]) != set(current["fixed"]):
            return False
        for name, cur in current["fixed"].items():
            old = stored["fixed"][name]
            if old["method"] != cur["method"]:
                return False
            if (same_z or cur["method"] == "explicit") and not np.isclose(
                    old["value"], cur["value"], rtol=1e-12, atol=0.0):
                return False
    except (KeyError, TypeError):  # record from an older version
        return False
    return True


def choose_outdir(root, spec, record, z, source="evo", dust=None):
    """Find the ``fixed=...`` folder for this run.

    Tries ``root/fixed=...``, then ``..._2``, ``..._3``, ... and returns the
    first whose stored records (``z=*/params.h5``) are consistent with
    ``record`` (see :func:`record_matches`): the same-z record if there is one,
    else every record in the folder. A folder with no records yet is also
    used. If none matches, the first unused suffix is returned (a new run).
    The run itself goes in the ``z=<z>`` subfolder of the returned folder.
    """
    base = fixed_label(spec, source, dust)
    k = 1
    while True:
        outdir = root / (base if k == 1 else f"{base}_{k}")
        if not outdir.exists():
            return outdir, "new"
        same = params_files(outdir, z)
        if same:
            ok = record_matches(read_params(same[0]), record, True)
        else:
            ok = all(record_matches(read_params(p), record, False)
                     for p in params_files(outdir))
        if ok:
            return outdir, "existing"
        print(f"  {outdir.name}: fixed values / priors differ from this run")
        k += 1


LABELS = {
    "eps0": r"$\epsilon_0$",
    "logMc": r"$\log_{10}(M_c/M_\odot)$",
    "a": r"$a$",
    "b": r"$b$",
    "sigma_UV": r"$\sigma_{\rm UV}$",
    "dsigma_UV_dlogMh": r"${\rm d}\sigma_{\rm UV}/{\rm d}\log_{10}M_{\rm h}$",
    "sigma_UV_Mlo": rf"$\sigma_{{\rm UV}}(10^{{{SIGMA_ANCHOR_LOGMH[0]:g}}}M_\odot)$",
    "sigma_UV_Mhi": rf"$\sigma_{{\rm UV}}(10^{{{SIGMA_ANCHOR_LOGMH[1]:g}}}M_\odot)$",
    "logMcut": r"$\log_{10}(M_{\rm cut}/M_\odot)$",
    "logMsat": r"$\log_{10}(M_{\rm sat}/M_\odot)$",
    "asat": r"$\alpha_{\rm sat}$",
}
# Joint power-law fits (--joint): <x>_0 is the value at the pivot redshift
# z_p, <x>_1 the exponent of (1+z)/(1+z_p); for masses of M itself.
_PL_SYMBOLS = {"eps0": r"\epsilon_0", "logMc": r"M_c", "a": "a", "b": "b",
               "sigma_UV": r"\sigma_{\rm UV}", "logMcut": r"M_{\rm cut}",
               "logMsat": r"M_{\rm sat}", "asat": r"\alpha_{\rm sat}",
               "dsigma_UV_dlogMh":
                   r"{\rm d}\sigma_{\rm UV}/{\rm d}\log_{10}M_{\rm h}",
               "sigma_UV_Mlo": rf"\sigma_{{\rm UV}}(10^{{{SIGMA_ANCHOR_LOGMH[0]:g}}})",
               "sigma_UV_Mhi": rf"\sigma_{{\rm UV}}(10^{{{SIGMA_ANCHOR_LOGMH[1]:g}}})"}
for _n, _sym in _PL_SYMBOLS.items():
    LABELS[f"{_n}_0"] = (rf"$\log_{{10}}({_sym}/M_\odot)\,|_{{z_p}}$"
                         if _n.startswith("log") else rf"${_sym}\,|_{{z_p}}$")
    LABELS[f"{_n}_1"] = rf"${_sym}$ exponent"
    LABELS[f"{_n}_d1pz"] = (   # slope per unit (1+z)/(1+z_p)
        rf"${{\rm d}}\log_{{10}}{_sym}/{{\rm d}}\tilde{{z}}$"
        if _n.startswith("log") or _n in LINEAR_IN_LOG10
        else rf"${{\rm d}}{_sym}/{{\rm d}}\tilde{{z}}$")
    # two-anchor form (--slope-evolution anchored): values at the lowest
    # and highest fitted redshift
    for _end in ("lo", "hi"):
        LABELS[f"{_n}_z{_end}"] = (
            rf"$\log_{{10}}({_sym}/M_\odot)\,|_{{z_{{\rm {_end}}}}}$"
            if _n.startswith("log") else rf"${_sym}\,|_{{z_{{\rm {_end}}}}}$")
    if not _n.startswith("log"):   # ratio form: A(z_hi) / A(z_lo)
        LABELS[f"{_n}_ratio"] = (rf"${_sym}\,|_{{z_{{\rm hi}}}}"
                                 rf"/{_sym}\,|_{{z_{{\rm lo}}}}$")


LABELS[SIGMA_DUTY] = r"$f_{\rm duty}$"
LABELS[SIGMA_Z_SLOPE] = r"${\rm d}\sigma_{\rm UV}/{\rm d}\log_{10}(1+z)$"
LABELS[SIGMA_VC_SLOPE] = r"${\rm d}\sigma_{\rm UV}/{\rm d}\log_{10}v_{\rm c}$"


# Shuntov et al. 2025 (A&A 699, A231), Table 2 (Appendix B): posterior
# medians of the HOD parameters in each redshift bin (Halpha at z~4.3 and
# z~5.4, [OIII] at z~7.3). Sampling-space names: a = beta, b = gamma,
# asat = alpha; masses are log10(M / Msun). The z~5.4 column equals
# halogal.config.DEFAULT_HOD_PARAMS.
SHUNTOV25_BINS = {
    "z4.3": {"eps0": 0.19, "logMc": 11.48, "a": 0.67, "b": 0.71,
             "sigma_UV": 0.68, "logMcut": 8.61, "logMsat": 12.67,
             "asat": 0.75},
    "z5.4": {"eps0": 0.19, "logMc": 11.64, "a": 0.69, "b": 0.65,
             "sigma_UV": 0.69, "logMcut": 9.57, "logMsat": 12.65,
             "asat": 0.85},
    "z7.3": {"eps0": 0.24, "logMc": 11.94, "a": 0.73, "b": 0.52,
             "sigma_UV": 0.56, "logMcut": 11.40, "logMsat": 12.75,
             "asat": 0.92},
}
SHUNTOV_SOURCES = ("evo",) + tuple(SHUNTOV25_BINS)


def shuntov25_values(z, source="evo"):
    """Shuntov+25 HOD parameters in sampling space (log10 masses).

    ``source="evo"``: their linear redshift evolution
    (``DEFAULT_REDSHIFT_EVOLUTION``) evaluated at ``z``. ``"z4.3"``,
    ``"z5.4"``, ``"z7.3"``: that bin's Table 2 posterior medians, used as
    they are whatever ``z`` is fitted.
    """
    if source in SHUNTOV25_BINS:
        # Shuntov+25 fit a mass-independent scatter: zero halo-mass slope,
        # sigma_UV at both anchor masses
        vals = dict(SHUNTOV25_BINS[source])
    elif source == "evo":
        model = ModelParametrization("evolution").params_for_redshift({}, z)
        vals = {sample: (np.log10(model[name]) if is_log else model[name])
                for name, sample, is_log, _, _ in HOD_PARAM_SPEC
                if name in model}
    else:
        raise ValueError(f"unknown Shuntov+25 source {source!r}")
    vals.setdefault(SIGMA_SLOPE, 0.0)
    for name in SIGMA_ANCHORS:
        vals[name] = vals["sigma_UV"]
    return vals


def shuntov_label(source):
    """Short label of a Shuntov+25 source, e.g. ``Shuntov+25 z=7.3``."""
    return ("Shuntov+25" if source == "evo"
            else f"Shuntov+25 z={source[1:]}")


def shuntov_method(source):
    """``method`` recorded in params.h5 for parameters fixed to Shuntov+25
    (plain ``Shuntov25`` for the evolution law, as in earlier records)."""
    return "Shuntov25" if source == "evo" else f"Shuntov25_{source}"


def param_priors(args=None):
    """:data:`PRIORS`, with ``--logMc-prior LO HI`` (a flat prior in
    place of the default Gaussian) and ``--sigma-prior LO HI`` (a flat prior
    on every scatter value: sigma_UV, or the anchors sigma_UV_Mlo and
    sigma_UV_Mhi -- in joint fits on each of their values at z_p, or at z_lo
    and z_hi) applied if given. Without ``--sigma-prior``, a scatter floor
    ``--sigma-min s`` > 0 raises the lower bound of those priors from 1e-3
    to s (Uniform(s, 10)): below the floor the model scatter is ~s whatever
    the value, so the likelihood would be flat there. ``args`` without
    ``sigma_min`` (runs from before the floor) keep Uniform(1e-3, 10)."""
    priors = dict(PRIORS)
    lims = getattr(args, "logMc_prior", None)
    if lims is not None:
        priors["logMc"] = Uniform(*lims)
    lims = getattr(args, "sigma_prior", None)
    floor = float(getattr(args, "sigma_min", 0.0) or 0.0)
    if lims is None and floor > 0.0:
        # (--sigma-evolution duty: sigma_UV_0 is only part of the scatter)
        lims = (0.0 if getattr(args, "sigma_evolution", None) == "duty"
                else floor, PRIORS["sigma_UV"].high)
    if lims is not None:
        for name in ("sigma_UV", *SIGMA_ANCHORS):
            priors[name] = Uniform(*lims)
    return priors


def build_parameters(shuntov, spec=None, priors=None):
    """Free parameters (all not in ``spec``) with their ``priors`` (default
    :data:`PRIORS`); fixed ones at their Shuntov+25 value (``None`` in
    ``spec``) or the explicit value."""
    spec = fixed_spec() if spec is None else spec
    priors = PRIORS if priors is None else priors
    params = []
    for name, prior in priors.items():
        if name in spec or name not in fit_names(spec):
            continue
        # Start walkers at the Shuntov+25 value when it lies inside the prior.
        start = shuntov[name] if np.isfinite(prior.logpdf(shuntov[name])) else None
        params.append(Parameter(name, prior, value=start))
    if not params:
        raise SystemExit("Every parameter is fixed: nothing to fit.")
    params += [Parameter(n, fixed=True, value=shuntov[n] if v is None else v)
               for n, v in spec.items()]
    return ParameterSet(params)


def model_uvlf(obs, parametrization, named, z, muv, dmuv=BIN_WIDTH):
    """Model Phi averaged over bins of width ``dmuv`` centred on ``muv``."""
    return obs.luminosity_function(
        muv, dmuv, **parametrization.params_for_redshift(named, z))


# Free parameters shown in log10 in the corner plot and the convergence
# traces (display only: they are sampled, and their priors defined, in linear
# space, and tau is estimated on the sampled values).
LOG10_DISPLAY = {"eps0": r"$\log_{10}\,\epsilon_0$",
                 "eps0_0": r"$\log_{10}\,\epsilon_0\,|_{z_p}$"}


def fixed_lines(spec, shuntov, ref):
    """One line per fixed parameter: its value and where it comes from."""
    return [f"{LABELS[n]} = {shuntov[n]:.2f} ({ref})" if v is None
            else f"{LABELS[n]} = {v:g}" for n, v in spec.items()] \
        + satellite_lines(spec)


def satellite_lines(spec):
    """Plot notes for a centrals-only fit and a mass-dependent sigma_UV."""
    from halogal.config import SIGMA_ANCHOR_LOGMH, SIGMA_LOGMH_PIVOT

    return (([] if getattr(spec, "satellites", True)
             else ["no satellites (centrals only)"])
            + ([rf"no galaxies below $T_{{\rm vir}} = {spec.tvir_min:g}$ K"]
               if getattr(spec, "tvir_min", 0.0) else [])
            + ([r"$\sigma_{\rm UV}^2 = \sigma_{{\rm UV},0}^2 + "
                r"[2.5\log_{10}(1+\eta)]^2\,p(1-p)$,"
                "\n" r"$\eta = (v_{\rm c}/v_0)^{-3a}$ ($0$ for $M_{\rm h}\geq M_c$), $p = f_{\rm duty}$"
                + ("" if getattr(spec, "f_duty", None) is None
                   else f" = {spec.f_duty:g}")
                + ("" if getattr(spec, "sigma_uv0", None) is None else
                   "\n" rf"$\sigma_{{{{\rm UV}},0}} = {spec.sigma_uv0:g}$ mag")]
               if getattr(spec, "sigma_evolution", None) == "duty" else
               {"slope": [rf"$\sigma_{{\rm UV}}$ at $\log_{{10}}M_{{\rm h}} = "
                          rf"{SIGMA_LOGMH_PIVOT:g}$, linear in "
                          rf"$\log_{{10}}M_{{\rm h}}$"],
                "anchors": [rf"$\sigma_{{\rm UV}}$ linear in "
                            rf"$\log_{{10}}M_{{\rm h}}$ through "
                            rf"$\log_{{10}}M_{{\rm h}} = {SIGMA_ANCHOR_LOGMH[0]:g},"
                            rf"\ {SIGMA_ANCHOR_LOGMH[1]:g}$"]}
               .get(getattr(spec, "sigma_mh", None), [])))


def plot_corner(result, truths, path, header, fixed_txt=""):
    """Corner plot with ``truths`` (dict by name; missing = none) marked,
    and ``header``, the chain length and ``fixed_txt`` to the right."""
    from halogal.inference import InferenceResult

    samples = np.array(result.samples, copy=True)
    labels, truth_list = [], []
    for j, n in enumerate(result.names):
        truth = truths.get(n)
        if n in LOG10_DISPLAY:
            samples[:, j] = np.log10(samples[:, j])
            labels.append(LOG10_DISPLAY[n])
            truth = (np.log10(truth) if truth is not None and truth > 0
                     else None)
        else:
            labels.append(LABELS.get(n, n))
        truth_list.append(truth)
    shown = InferenceResult(result.names, samples, weights=result.weights)
    fig = shown.corner_plot(
        labels=labels, truths=truth_list,
        truth_color="tab:red", title_fmt=".2f",
        title_kwargs={"fontsize": 11}, label_kwargs={"fontsize": 13},
    )
    ex = result.extras
    n_steps = ex["n_iterations"]
    if result.backend == "dynesty":
        chain_txt = (
            rf"nested sampling: $N_{{\rm live}}$ = {ex['nlive']}, "
            f"{n_steps} iterations\n"
            rf"$\ln Z$ = {result.log_evidence:.2f} $\pm$ "
            f"{result.log_evidence_err:.2f}, ESS = {ex['ess']:.0f}"
            + ("\nINTERRUPTED: provisional posterior,\n"
               rf"remaining $\Delta\ln Z$ = {ex['dlogz_remaining']:.2g}"
               if "dlogz_remaining" in ex else ""))
    else:
        # The emcee tau estimate itself (no N/50 fallback, which would make
        # this ratio identically 1): convergence needs N_steps/(50 tau_max) > 1.
        tau_est = float(np.max(ex["autocorr_time"]))
        chain_txt = (
            rf"$N_{{\rm walkers}}$ = {ex['nwalkers']}, "
            rf"$N_{{\rm steps}}$ = {n_steps}" "\n"
            rf"$N_{{\rm steps}}/(50\,\tau_{{\max}})$ = "
            f"{n_steps / (50 * tau_est):.2f}")
    # To the right of the grid, so it never overlaps a panel whatever the
    # number of free parameters (savefig's tight bbox widens the figure).
    fig.text(1.0, 0.98,
             header + "\n\n" + chain_txt
             + ("\n\nfixed:\n" + fixed_txt if fixed_txt else ""),
             fontsize=11, va="top", ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def goodness_of_fit(chi2, n_data, n_free):
    """Reduced chi^2 and the chi^2 p-value for ``n_data - n_free`` dof.

    The p-value is P(chi^2 >= observed) for a chi^2 distribution with
    ``dof`` degrees of freedom. It is approximate here: the split-normal
    chi^2 is only chi^2-distributed when the errors are near-symmetric, and
    the parameters are evaluated at the posterior median, not the best fit.

    ``n_sigma`` is the equivalent two-sided Gaussian significance of the
    p-value (p = 0.0027 <-> 3 sigma), computed from log p so that it stays
    finite for p far below double precision.
    """
    from scipy.special import ndtri_exp
    from scipy.stats import chi2 as chi2_dist

    dof = n_data - n_free
    if dof <= 0:
        return dict(chi2=chi2, dof=dof, chi2_red=np.nan, p_value=np.nan,
                    n_sigma=np.nan)
    log_p = chi2_dist.logsf(chi2, dof)
    return dict(chi2=chi2, dof=dof, chi2_red=chi2 / dof,
                p_value=float(np.exp(log_p)),
                n_sigma=float(-ndtri_exp(log_p - np.log(2.0))))


def plot_observables(like, z):
    """``Observables`` at z on the likelihood's HMF grid.

    The same coarse HMF grid as the likelihood (as GaussianLikelihood seeds
    it), so the curves are the fitted model and ~2x faster to compute.
    """
    obs = Observables(HODModel(z=z, **like.model_kwargs))
    if like.hmf_points is not None:
        from halogal.cosmology import get_halo_mass_function
        obs._hmf_cache[z] = get_halo_mass_function(
            z, M_min=6, M_max=15, num_points=like.hmf_points)
    return obs


def posterior_draws(result, n_draws=200, seed=0):
    """``n_draws`` posterior samples (named dicts), drawn without
    replacement. The same ``seed`` gives the same draws in every plot."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(result.samples),
                     size=min(n_draws, len(result.samples)), replace=False)
    return [result.parameter_set.to_dict(result.samples[i]) for i in idx]


def z_range_tex(z):
    """``$6.5 < z < 7.5$`` for an EPOCHS-v2 bin, ``$z \\sim 3$`` for a bin of
    literature data only (joint fits with ``--bouwens21`` etc.)."""
    if z in ZBIN_EDGES:
        zlo, zhi = ZBIN_EDGES[z]
        return f"${zlo:g} < z < {zhi:g}$"
    return rf"$z \sim {z:g}$"


def fit_title(result, z, what="EPOCHS-v2 UVLF"):
    free_txt = ", ".join(LABELS.get(n, n) for n in result.names)
    return f"{what}, {z_range_tex(z)}\nfree: {free_txt}"


def fixed_box(ax, spec, shuntov, ref, x=0.03, y=0.97, ha="left", va="top"):
    """Text box listing the fixed parameters and their values. Returns the
    text artist, or None if nothing is fixed."""
    lines = fixed_lines(spec, shuntov, ref)
    if lines:
        return ax.text(x, y, "fixed:\n" + "\n".join(lines),
                       transform=ax.transAxes, ha=ha, va=va, fontsize=9,
                       bbox=dict(boxstyle="round", fc="white", ec="0.7",
                                 alpha=0.9))
    return None


def plot_uvlf_residuals(result, like, dataset, data_all, shuntov, z, muv_max,
                        path, n_draws=200, seed=0, grid_step=0.1, spec=None,
                        ref="Shuntov+25", n_free=None, lit=()):
    """Data, model band and log residuals of one redshift bin.

    ``n_free`` (default: the free parameters of ``result``) is subtracted
    from the bin's points for the dof; a joint fit passes 0, as its free
    parameters are shared by all bins. ``lit`` is a list of fitted
    literature sets ``(Dataset, data dict)`` at this z: shown with their own
    markers, and included in the residuals and chi^2. The model curves are
    averaged over the EPOCHS-v2 bin width; each set's residuals use the model
    averaged over its own bin widths, as fitted. ``dataset`` and ``data_all``
    are None for a joint-fit bin of literature data only (``--bouwens21`` etc.).
    """
    epochs = dataset is not None
    if not epochs:   # no EPOCHS-v2 points: empty arrays in their place
        data_all = {k: np.zeros(0) for k in DATA_ARRAYS}
    parametrization = like.parametrization
    obs = plot_observables(like, z)

    bright = min([-23.5] + [float(np.min(d["MUV"] - d["dMUV"] / 2)) - 0.2
                            for _, d in lit])
    muv_grid = np.arange(np.floor(bright * 2) / 2, -16.5 + grid_step / 2,
                         grid_step)
    draws = np.array([model_uvlf(obs, parametrization, named, z, muv_grid)
                      for named in posterior_draws(result, n_draws, seed)])
    lo, hi = np.percentile(draws, [16, 84], axis=0)
    median = result.median_params()
    phi_med = model_uvlf(obs, parametrization, median, z, muv_grid)
    phi_shuntov = model_uvlf(obs, parametrization, shuntov, z, muv_grid)

    # Goodness of fit at the posterior median, using the likelihood's own
    # model and split-normal chi^2 (side-selected errors).
    predicted = like.predict_all(median)
    fitted = ([dataset] if epochs else []) + [ds for ds, _ in lit]
    stats = goodness_of_fit(
        sum(ds.chi2(predicted[ds.label]["model"]) for ds in fitted),
        sum(ds.data.size for ds in fitted),
        len(result.names) if n_free is None else n_free)

    # Points excluded by the magnitude cut (shown, not fitted).
    excl = data_all["MUV"] > muv_max if muv_max is not None else \
        np.zeros(len(data_all["MUV"]), bool)
    model_excl = model_uvlf(obs, parametrization, median, z,
                            data_all["MUV"][excl]) if excl.any() else []

    fig, (ax, axr) = plt.subplots(
        2, 1, sharex=True, figsize=(7, 7.5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    # Model curves are bin-averaged over BIN_WIDTH, like the fitted points.
    ax.fill_between(muv_grid, lo, hi, color="tab:blue", alpha=0.3, lw=0,
                    label="posterior 16-84%")
    ax.plot(muv_grid, phi_med, color="tab:blue", lw=2, label="posterior median")
    ax.plot(muv_grid, phi_shuntov, color="tab:red", ls="--", lw=1.5,
            label=f"{ref} at $z={z:g}$" if ref == "Shuntov+25" else ref)

    fit = ~excl
    if epochs:
        ax.errorbar(data_all["MUV"][fit], data_all["phi"][fit],
                    yerr=[data_all["phi_err_low"][fit],
                          data_all["phi_err_upp"][fit]],
                    fmt="o", color="k", ms=6, capsize=2,
                    label="EPOCHS-v2 (fitted)", zorder=5)
    if excl.any():
        ax.errorbar(data_all["MUV"][excl], data_all["phi"][excl],
                    yerr=[data_all["phi_err_low"][excl],
                          data_all["phi_err_upp"][excl]],
                    fmt="o", mfc="none", color="0.5", ms=6, capsize=2,
                    label="EPOCHS-v2 (not fitted)", zorder=5)
    for ds, d in lit:
        ax.errorbar(d["MUV"], d["phi"], yerr=[d["phi_err_low"],
                                               d["phi_err_upp"]],
                    capsize=2, ms=6, mec="k", zorder=6,
                    label=f"{d['name']} ({d['survey']})",
                    **LIT_STYLES.get(d["name"], dict(fmt="s")))
    # Lower error bars reaching zero would vanish on a log axis; clip the view.
    phi_all = np.concatenate([data_all["phi"]] + [d["phi"] for _, d in lit])
    low_all = np.concatenate([data_all["phi_err_low"]]
                             + [d["phi_err_low"] for _, d in lit])
    upp_all = np.concatenate([data_all["phi_err_upp"]]
                             + [d["phi_err_upp"] for _, d in lit])
    ymin = 0.3 * np.min(phi_all - low_all, where=phi_all - low_all > 0,
                        initial=np.min(phi_all))
    ax.set_yscale("log")
    ax.set_ylim(max(ymin, 1e-9), 3 * np.max(phi_all + upp_all))
    ax.set_ylabel(r"$\Phi\ [{\rm Mpc^{-3}\,mag^{-1}}]$")
    ax.set_title(fit_title(result, z) if epochs else fit_title(
        result, z, " + ".join(dict.fromkeys(d["name"] for _, d in lit))
        + " UVLF"), fontsize=11)
    spec = fixed_spec() if spec is None else spec
    fixed_box(ax, spec, shuntov, ref)
    ax.legend(loc="lower right", fontsize=9,
              title=rf"model averaged over $\Delta M_{{\rm UV}}={BIN_WIDTH:g}$",
              title_fontsize=9)

    # log10(Phi_obs / Phi_model) at the posterior median. The error bars are
    # the data errors in log space; a lower bar reaching Phi_obs <= 0 is cut
    # at the bottom of the panel.
    def log_ratio(phi, err_lo, err_hi, model):
        y = np.log10(phi / model)
        lo_edge = phi - err_lo
        y_lo = np.where(lo_edge > 0,
                        np.log10(np.where(lo_edge > 0, lo_edge, 1.0) / model),
                        -np.inf)
        y_hi = np.log10((phi + err_hi) / model)
        return y, y_lo, y_hi

    parts = []
    if epochs:
        y_fit, lo_fit, hi_fit = log_ratio(
            dataset.data, dataset.sigma_low, dataset.sigma_upp,
            predicted[dataset.label]["model"])
        parts.append((dataset.x, y_fit, lo_fit, hi_fit,
                      dict(fmt="o", color="k", ms=6, capsize=2)))
    if excl.any():
        y_ex, lo_ex, hi_ex = log_ratio(
            data_all["phi"][excl], data_all["phi_err_low"][excl],
            data_all["phi_err_upp"][excl], model_excl)
        parts.append((data_all["MUV"][excl], y_ex, lo_ex, hi_ex,
                      dict(fmt="o", mfc="none", color="0.5", ms=6, capsize=2)))
    for ds, d in lit:
        y_l, lo_l, hi_l = log_ratio(ds.data, ds.sigma_low, ds.sigma_upp,
                                    predicted[ds.label]["model"])
        parts.append((ds.x, y_l, lo_l, hi_l,
                      dict(ms=6, capsize=2, mec="k",
                           **LIT_STYLES.get(d["name"], dict(fmt="s")))))
    finite = np.concatenate([np.concatenate([lo[np.isfinite(lo)], hi])
                             for _, _, lo, hi, _ in parts])
    lim = max(0.5, 1.15 * np.max(np.abs(finite)))
    axr.axhline(0, color="k", lw=0.8)
    for x, y, lo, hi, style in parts:
        # (not above the point itself, should that fall below the panel)
        lo_clipped = np.where(np.isfinite(lo), lo, np.minimum(-lim, y))
        axr.errorbar(x, y, yerr=[y - lo_clipped, hi - y], **style)
    axr.set_ylim(-lim, lim)
    axr.grid(axis="y", color="0.9", lw=0.6)
    axr.set_ylabel(r"$\log_{10}(\Phi_{\rm obs}/\Phi_{\rm model})$")
    axr.set_xlabel(r"$M_{\rm UV}$")
    axr.text(0.02, 0.95,
             rf"$\chi^2_\nu = {stats['chi2']:.1f}/{stats['dof']} = "
             rf"{stats['chi2_red']:.2f}$,  $p = {stats['p_value']:.2g}$ "
             rf"(${stats['n_sigma']:.1f}\sigma$)",
             transform=axr.transAxes, ha="left", va="top", fontsize=10,
             bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    for a in (ax, axr):
        if muv_max is not None:
            a.axvline(muv_max + BIN_WIDTH / 2, color="0.4", ls=":", lw=1)
    axr.set_xlim(muv_grid[0], muv_grid[-1])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return stats


# Markers of the literature sets (as in EPOCHS-v2/scripts/hod_param_impact.py).
LIT_STYLES = {
    "Bowler+17": dict(fmt="p", color="tab:green"),
    "Varadaraj+23": dict(fmt="v", color="tab:cyan"),
    "Varadaraj+26": dict(fmt="h", color="tab:purple"),
    "Bouwens+21": dict(fmt="D", color="tab:orange"),
    "Bowler+15": dict(fmt="<", color="tab:olive"),
    "Stefanon+19": dict(fmt=">", color="tab:brown"),
    "Bowler+20": dict(fmt="P", color="tab:pink"),
}


def literature_sets(lit_arg, z, muv_max, extra=(), epochs=True):
    """Literature UVLF sets to fit at z: ``[(Dataset, data dict), ...]``.

    ``lit_arg`` is ``--lit``: None (no literature), [] (the defaults at z,
    :data:`DEFAULT_LITERATURE`) or a list of names. ``extra`` names more sets
    to fit whatever ``--lit`` is (``--bouwens21`` etc.). Sets with no data within
    0.5 of z (or none passing the M_UV cut) are skipped with a note.
    ``epochs`` is False for a joint-fit bin without EPOCHS-v2 data.
    """
    names = (() if lit_arg is None
             else DEFAULT_LITERATURE.get(float(z), ()) if len(lit_arg) == 0
             else lit_arg)
    names = list(dict.fromkeys([*names, *extra]))
    if not names:
        return []
    out = []
    for name in names:
        d = load_literature_uvlf(name, z, muv_max=muv_max)
        if d is None:
            print(f"  {name}: no data at z = {z:g} (within 0.5); not fitted")
            continue
        ds = Dataset.uvlf(z=z, MUV=d["MUV"], phi=d["phi"],
                          sigma_low=d["phi_err_low"],
                          sigma_upp=d["phi_err_upp"], dMUV=d["dMUV"],
                          label=f"{name} z={z:g}")
        print(f"  {name} ({d['survey']}, z = {d['z']:g}): fitting "
              f"{ds.data.size} bins, M_UV = {d['MUV'].min():g} to "
              f"{d['MUV'].max():g}")
        out.append((ds, d))
    if not out and epochs:
        print(f"  no literature data at z = {z:g}: fitting EPOCHS-v2 only")
    return out


def literature_line(lit):
    """``\n+ Bowler+17, ...`` for plot headers; empty without literature."""
    names = list(dict.fromkeys(d["name"] for _, d in lit))
    return "\n+ " + ", ".join(names) if names else ""


def literature_settings(lit):
    """Run settings of the literature sets (added only when some are fitted,
    so the settings of EPOCHS-only runs, and their resumes, are unchanged)."""
    import hashlib

    if not lit:
        return {}
    h = hashlib.sha256()
    for ds, _ in lit:
        for arr in (np.atleast_1d(ds.z), ds.x, ds.data, ds.sigma_low,
                    ds.sigma_upp, np.broadcast_to(np.asarray(ds.dMUV, float),
                                                  ds.x.shape)):
            h.update(np.ascontiguousarray(arr, dtype=float).tobytes())
    return {"literature": [ds.label for ds, _ in lit],
            "literature_sha256": h.hexdigest()}


def write_literature(path, lit):
    """Save the fitted literature points to the params file: group
    ``literature/<set label>`` with datasets ``MUV``, ``phi``, ``phi_err_low``,
    ``phi_err_upp``, ``dMUV`` and attributes ``name``, ``survey``, ``z``
    (fit) and ``z_table``. The group is removed when none are fitted."""
    import h5py

    with h5py.File(path, "a") as f:
        if "literature" in f:
            del f["literature"]
        if not lit:
            return
        grp = f.create_group("literature")
        for ds, d in lit:
            sub = grp.create_group(ds.label)
            for k in DATA_ARRAYS + ("dMUV",):
                sub.create_dataset(k, data=np.asarray(d[k], float))
            sub.attrs.update(name=d["name"], survey=d["survey"],
                             z=float(ds.z), z_table=d["z"])


# Halo-mass grid of the SFE-Mhalo and M_UV-Mhalo plots, log10(Mh / Msun).
LOG10_MH_GRID = np.linspace(8.0, 14.0, 241)
SHUNTOV25_BIAS_FILE = REPO / "examples" / "shuntov25_data" / \
    "Galaxy-bias_vs_z.ecsv"


def ref_label(ref, z):
    return f"{ref} at $z={z:g}$" if ref == "Shuntov+25" else ref


def set_model(obs, parametrization, named, z):
    """Set the HOD model of ``obs`` to the named (sampling-space) parameters
    at z, and return it."""
    obs.hod_model.update_parameters(
        **parametrization.params_for_redshift(named, z))
    return obs.hod_model


def halo_relation(result, like, shuntov, z, func, n_draws=200, seed=0):
    """``func(model, Mh)`` on :data:`LOG10_MH_GRID` for the posterior.

    Returns the 16th/84th percentiles over ``n_draws`` posterior draws (the
    same draws as the UVLF band), and the curves at the posterior median and
    at the Shuntov+25 reference values.
    """
    obs = plot_observables(like, z)
    par = like.parametrization
    Mh = 10**LOG10_MH_GRID
    draws = np.array([func(set_model(obs, par, named, z), Mh)
                      for named in posterior_draws(result, n_draws, seed)])
    lo, hi = np.percentile(draws, [16, 84], axis=0)
    return dict(lo=lo, hi=hi,
                median=func(set_model(obs, par, result.median_params(), z), Mh),
                ref=func(set_model(obs, par, shuntov, z), Mh))


def fitted_muv_range(dataset):
    """Brightest and faintest edge of the fitted M_UV bins of a Dataset, or
    of a list of them (EPOCHS-v2 and any literature sets)."""
    datasets = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    lo, hi = [], []
    for d in datasets:
        half = np.broadcast_to(np.asarray(d.dMUV, float), d.x.shape) / 2
        lo.append(np.min(d.x - half))
        hi.append(np.max(d.x + half))
    return min(lo), max(hi)


def fitted_mh_range(muv_of_mh, dataset):
    """log10 Mh range over which the (median) mean M_UV(Mh) lies within the
    fitted M_UV bins, or None. Approximate: scatter (sigma_UV) spreads each
    magnitude over a range of halo masses."""
    bright, faint = fitted_muv_range(dataset)
    inside = (muv_of_mh >= bright) & (muv_of_mh <= faint)
    if not inside.any():
        return None
    return LOG10_MH_GRID[inside].min(), LOG10_MH_GRID[inside].max()


def plot_sfe_mhalo(result, like, dataset, shuntov, z, path, n_draws=200,
                   seed=0, spec=None, ref="Shuntov+25"):
    """Star-formation efficiency eps(Mh) = SFR / (f_b dMh/dt): posterior
    median and 16-84% band, the reference curve, and the halo-mass range the
    fitted UVLF bins map onto."""
    sfe = halo_relation(result, like, shuntov, z,
                        lambda m, Mh: m.star_formation_efficiency(Mh),
                        n_draws, seed)
    muv = halo_relation(result, like, shuntov, z,
                        lambda m, Mh: m.MUV(Mh), n_draws=1, seed=seed)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    mh_fit = fitted_mh_range(muv["median"], dataset)
    if mh_fit is not None:
        ax.axvspan(*mh_fit, color="0.92", lw=0, zorder=0,
                   label="fitted $M_{\\rm UV}$ bins (median relation)")
    ax.fill_between(LOG10_MH_GRID, sfe["lo"], sfe["hi"], color="tab:blue",
                    alpha=0.3, lw=0, label="posterior 16-84%")
    ax.plot(LOG10_MH_GRID, sfe["median"], color="tab:blue", lw=2,
            label="posterior median")
    ax.plot(LOG10_MH_GRID, sfe["ref"], color="tab:red", ls="--", lw=1.5,
            label=ref_label(ref, z))
    ax.set_yscale("log")
    ax.set_ylim(max(1e-4, 0.5 * np.min(sfe["median"])),
                2 * max(np.max(sfe["hi"]), np.max(sfe["ref"])))
    ax.set_xlim(LOG10_MH_GRID[0], LOG10_MH_GRID[-1])
    ax.set_xlabel(r"$\log_{10}(M_{\rm h}/M_\odot)$")
    ax.set_ylabel(r"$\epsilon(M_{\rm h}) = {\rm SFR}\,/\,"
                  r"(f_{\rm b}\,\dot M_{\rm h})$")
    ax.set_title(fit_title(result, z, "SFE from the EPOCHS-v2 UVLF fit"),
                 fontsize=11)
    fixed_box(ax, fixed_spec() if spec is None else spec, shuntov, ref)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_muv_mhalo(result, like, dataset, shuntov, z, path, n_draws=200,
                   seed=0, spec=None, ref="Shuntov+25"):
    """Mean M_UV(Mh) of centrals (dust attenuated, as fitted): posterior
    median and 16-84% band, +-sigma_UV about the median (the intrinsic
    log-normal scatter of the HOD; a function of Mh with --sigma-mh), the
    reference curve, and the fitted M_UV bins."""
    muv = halo_relation(result, like, shuntov, z,
                        lambda m, Mh: m.MUV(Mh), n_draws, seed)
    median_model = set_model(plot_observables(like, z), like.parametrization,
                             result.median_params(), z)   # free or fixed
    sigma = np.broadcast_to(median_model.scatter(10**LOG10_MH_GRID),
                            LOG10_MH_GRID.shape)
    sigma_txt = (rf"$\sigma_{{\rm UV}}={sigma[0]:.2f}$" if np.all(sigma == sigma[0])
                 else rf"$\sigma_{{\rm UV}}(M_{{\rm h}})$")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bright, faint = fitted_muv_range(dataset)
    ax.axhspan(bright, faint, color="0.92", lw=0, zorder=0,
               label=r"fitted $M_{\rm UV}$ bins")
    for sign in (-1, 1):
        ax.plot(LOG10_MH_GRID, muv["median"] + sign * sigma,
                color="tab:blue", ls=":", lw=1.2,
                label=(rf"median $\pm\,\sigma_{{\rm UV}}$ "
                       rf"({sigma_txt}, scatter)"
                       if sign > 0 else None))
    ax.fill_between(LOG10_MH_GRID, muv["lo"], muv["hi"], color="tab:blue",
                    alpha=0.3, lw=0, label="posterior 16-84%")
    ax.plot(LOG10_MH_GRID, muv["median"], color="tab:blue", lw=2,
            label="posterior median")
    ax.plot(LOG10_MH_GRID, muv["ref"], color="tab:red", ls="--", lw=1.5,
            label=ref_label(ref, z))
    ax.set_xlim(LOG10_MH_GRID[0], LOG10_MH_GRID[-1])
    curves = np.concatenate([muv["lo"], muv["hi"], muv["ref"]])
    ax.set_ylim(min(np.max(curves), faint + 4) + 0.5,
                min(np.min(curves), bright) - 0.5)   # brighter up
    ax.set_xlabel(r"$\log_{10}(M_{\rm h}/M_\odot)$")
    ax.set_ylabel(r"$\langle M_{\rm UV}\rangle(M_{\rm h})$ (dust attenuated)")
    ax.set_title(fit_title(result, z, r"$M_{\rm UV}$-$M_{\rm h}$ from the "
                           "EPOCHS-v2 UVLF fit"), fontsize=11)
    fixed_box(ax, fixed_spec() if spec is None else spec, shuntov, ref)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def auv_of_mh(model, Mh):
    """Dust attenuation A_UV(Mh) of the mean central: observed minus
    intrinsic M_UV at the model's SFR(Mh), for whatever dust model it uses."""
    return model.MUV(Mh) - MUV_from_SFR(model.sfr(Mh), model.z, dust=None)


#: ``--dust`` choices: (dust model, label for plots).
DUST_CHOICES = {
    "bouwens14": (DEFAULT_DUST, r"Bouwens+14 $\beta$-$M_{\rm UV}$"),
    "epochs": (BetaDust(LinearBetaMUV.epochs_paper1()),
               r"EPOCHS Paper-1 $\beta$-$M_{\rm UV}$"),
    # the default (since 2026-12-16): Bouwens+14 below z = 7, from z = 7
    # its z = 7 slope through the EPOCHS Paper-1 beta(M_UV = -19, z)
    "b14epochs": (BetaDust(SwitchZBetaMUV.bouwens14_epochs(z_switch=7.0)),
                  r"B14 ($z<7$); B14 $z=7$ slope, EPOCHS Paper-1 "
                  r"$\beta(z)$ ($z\geq7$)"),
    # the same switching at z = 8: 'b14epochs' before 2026-12-16 (folders
    # dust=b14epochs without _sigmaMin=); kept so those runs rebuild
    "b14epochsz8": (BetaDust(SwitchZBetaMUV.bouwens14_epochs(z_switch=8.0)),
                    r"B14 ($z<8$); B14 $z=8$ slope, EPOCHS Paper-1 "
                    r"$\beta(z)$ ($z\geq8$)"),
    "none": (NoDust(), "no dust"),
}


def model_kwargs(args):
    """Fixed model settings of the fit (``GaussianLikelihood.model_kwargs``):
    dust, satellites and the scatter floor (``--sigma-min``), always given
    explicitly as the model default is a floor of 0.3: ``args`` without
    ``sigma_min`` (runs rebuilt from before the option) get 0, no floor."""
    return {"dust": dust_model(args.dust), "satellites": args.satellites,
            "sigma_min": float(getattr(args, "sigma_min", 0.0) or 0.0),
            **({"Tvir_min": float(args.tvir_min)}
               if getattr(args, "tvir_min", 0.0) else {})}


#: Other accepted ``--dust`` names, mapped to the DUST_CHOICES key they mean.
DUST_ALIASES = {"default": "b14epochs"}


def dust_name(name, c0=None, c1=None):
    """Name of the ``--dust`` choice ``name`` with ``A_UV = C0 + C1 beta``
    (``--dust-C0``, ``--dust-C1``; None: the Meurer+99 value), e.g.
    ``b14epochs_C0=4_C1=1.99``; plain ``name`` if both are Meurer+99's, so
    that these runs share the folder of those without the options."""
    c0 = DUST_C0 if c0 is None else float(c0)
    c1 = DUST_C1 if c1 is None else float(c1)
    if (c0, c1) == (DUST_C0, DUST_C1):
        return name
    return f"{name}_C0={c0!r}_C1={c1!r}".replace(".0_", "_").removesuffix(".0")


def dust_model(name):
    """The dust model of a ``--dust`` choice, or of a :func:`dust_name`."""
    preset, _, coeffs = name.partition("_C0=")
    dust = DUST_CHOICES[preset][0]
    if not coeffs:
        return dust
    c0, c1 = (float(c) for c in coeffs.split("_C1="))
    return dust.with_params(dA_dbeta=c1, beta_intr=-c0 / c1)


def dust_setting(name):
    """The dust model as stored in the run settings: its full repr, so a
    change to a preset's numbers also counts as a different posterior."""
    return repr(dust_model(name))


def fit_dust(like):
    """Dust model the likelihood's HOD models use."""
    return resolve_dust(like.model_kwargs.get("dust", DEFAULT_DUST))


def fit_has_dust(like):
    """Whether the fitted model applies dust."""
    return not isinstance(fit_dust(like), NoDust)


def plot_auv_mhalo(result, like, dataset, shuntov, z, path, n_draws=200,
                   seed=0, spec=None, ref="Shuntov+25"):
    """Dust attenuation A_UV(Mh) of the mean central: posterior median and
    16-84% band, the reference curve, and the halo-mass range the fitted
    M_UV bins map onto. The dust prescription (A_UV at fixed observed M_UV)
    is fixed in the fit, so A_UV(Mh) varies between draws only through
    M_UV(Mh)."""
    auv = halo_relation(result, like, shuntov, z, auv_of_mh, n_draws, seed)
    muv = halo_relation(result, like, shuntov, z,
                        lambda m, Mh: m.MUV(Mh), n_draws=1, seed=seed)
    dust = fit_dust(like)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    mh_fit = fitted_mh_range(muv["median"], dataset)
    if mh_fit is not None:
        ax.axvspan(*mh_fit, color="0.92", lw=0, zorder=0,
                   label="fitted $M_{\\rm UV}$ bins (median relation)")
    ax.fill_between(LOG10_MH_GRID, auv["lo"], auv["hi"], color="tab:blue",
                    alpha=0.3, lw=0, label="posterior 16-84%")
    ax.plot(LOG10_MH_GRID, auv["median"], color="tab:blue", lw=2,
            label="posterior median")
    ax.plot(LOG10_MH_GRID, auv["ref"], color="tab:red", ls="--", lw=1.5,
            label=ref_label(ref, z))
    ax.set_xlim(LOG10_MH_GRID[0], LOG10_MH_GRID[-1])
    ax.set_ylim(0, 1.15 * max(np.max(auv["hi"]), np.max(auv["ref"]), 0.1))
    ax.set_xlabel(r"$\log_{10}(M_{\rm h}/M_\odot)$")
    ax.set_ylabel(r"$A_{\rm UV}(M_{\rm h})$ [mag]")
    ax.set_title(fit_title(result, z, r"$A_{\rm UV}$-$M_{\rm h}$ from the "
                           "EPOCHS-v2 UVLF fit") + "\n" + dust_label(dust),
                 fontsize=10)
    # A_UV rises with Mh, so the upper left is free: the fixed box there and
    # the legend directly below it.
    box = fixed_box(ax, fixed_spec() if spec is None else spec, shuntov, ref)
    top = 0.99
    if box is not None:
        fig.canvas.draw()
        top = ax.transAxes.inverted().transform_bbox(
            box.get_bbox_patch().get_window_extent()).y0 - 0.02
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, top), fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def dust_label(dust):
    """Short description of a dust model for plot annotations."""
    rel = getattr(dust, "beta_relation", None)
    if rel is None:
        return "dust: none" if isinstance(dust, NoDust) else \
            f"dust: {type(dust).__name__}"
    slope, bint = dust.dA_dbeta, dust.beta_intr
    names = [label for model, label in DUST_CHOICES.values()
             if getattr(model, "beta_relation", None) == rel]
    parts = names[:1] or [type(rel).__name__.replace(
        "BetaMUV", r" $\beta$-$M_{\rm UV}$")]
    if hasattr(slope, "value") and hasattr(bint, "value"):
        parts.append(rf"$A_{{\rm UV}}={slope.value:.2f}"
                     rf"(\beta{-bint.value:+.2f})$")
    parts.append(rf"{dust.scatter_average}-avg. $\sigma_\beta$")
    return "dust: " + ", ".join(parts)


def shuntov25_threshold_bias(z):
    """Shuntov+25's published model bias of M_UV < thresh samples at z
    (interpolated in their bias-vs-z table): ``(thresholds, bias)``, or None
    if z is outside the table."""
    from astropy.table import Table

    if not SHUNTOV25_BIAS_FILE.exists():
        return None
    tab = Table.read(SHUNTOV25_BIAS_FILE, format="ascii.ecsv")
    zs = np.asarray(tab["Redshift"], float)
    if not zs.min() <= z <= zs.max():
        return None
    cols = [c for c in tab.colnames if c.startswith("Bias_MUV")]
    thresh = np.array([float(c[len("Bias_MUV"):]) for c in cols])
    bias = np.array([np.interp(z, zs, np.asarray(tab[c], float))
                     for c in cols])
    return thresh, bias


def plot_galaxy_bias(result, like, dataset, shuntov, z, muv_max, path,
                     n_draws=200, seed=0, grid_step=0.1, spec=None,
                     ref="Shuntov+25"):
    """Large-scale galaxy bias predicted by the fit (Tinker+10 halo bias).

    Left: b_g in M_UV bins of the data bin width (as the UVLF is averaged).
    Right: b_g of the cumulative M_UV < M_UV,thresh samples that clustering
    measurements use, with Shuntov+25's published model values at z.
    """
    par = like.parametrization
    obs = plot_observables(like, z)
    draws = posterior_draws(result, n_draws, seed)
    median = result.median_params()
    muv_grid = np.arange(-23.5, -16.5 + grid_step / 2, grid_step)
    thresh_grid = np.arange(-23.0, -16.0 + grid_step / 2, grid_step)

    def binned(named):
        b = obs.galaxy_bias(muv_grid, BIN_WIDTH,
                            **par.params_for_redshift(named, z))
        return np.where(b > 0, b, np.nan)   # 0 = no galaxies in the bin

    def cumulative(named):
        p = par.params_for_redshift(named, z)
        return np.array([obs.mean_bias(t, **p) for t in thresh_grid])

    panels = []
    for grid, func in ((muv_grid, binned), (thresh_grid, cumulative)):
        curves = np.array([func(d) for d in draws])
        lo, hi = np.nanpercentile(curves, [16, 84], axis=0)
        panels.append((grid, lo, hi, func(median), func(shuntov)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True,
                             gridspec_kw={"wspace": 0.05})
    for ax, (grid, lo, hi, med, refc) in zip(axes, panels):
        ax.fill_between(grid, lo, hi, color="tab:blue", alpha=0.3, lw=0,
                        label="posterior 16-84%")
        ax.plot(grid, med, color="tab:blue", lw=2, label="posterior median")
        ax.plot(grid, refc, color="tab:red", ls="--", lw=1.5,
                label=ref_label(ref, z))
        if muv_max is not None:
            ax.axvline(muv_max + BIN_WIDTH / 2, color="0.4", ls=":", lw=1,
                       label="fit cut")
        ax.set_xlim(grid[0], grid[-1])
        ax.grid(color="0.93", lw=0.6)
    published = shuntov25_threshold_bias(z)
    if published is not None:
        axes[1].plot(*published, "D", color="tab:red", mfc="white", ms=7,
                     zorder=5, label="Shuntov+25 published\n"
                                     f"(z-evolution model) at $z={z:g}$")
    axes[0].set_xlabel(r"$M_{\rm UV}$ (bin of width "
                       rf"$\Delta M_{{\rm UV}}={BIN_WIDTH:g}$)")
    axes[1].set_xlabel(r"$M_{\rm UV,thresh}$  (sample $M_{\rm UV} < "
                       r"M_{\rm UV,thresh}$)")
    axes[0].set_ylabel(r"galaxy bias $b_{\rm g}$")
    axes[0].set_title(r"$b_{\rm g}(M_{\rm UV})$, binned", fontsize=11)
    axes[1].set_title(r"$b_{\rm g}(<M_{\rm UV,thresh})$, cumulative",
                      fontsize=11)
    finite = np.concatenate([np.ravel(p[1:]) for p in panels])
    finite = finite[np.isfinite(finite)]
    axes[0].set_ylim(0.9 * finite.min(), 1.1 * finite.max())
    axes[0].legend(loc="upper right", fontsize=9)
    axes[1].legend(loc="upper right", fontsize=9)
    # Right of the panels, clear of the curves and published points.
    fixed_box(axes[1], fixed_spec() if spec is None else spec, shuntov, ref,
              x=1.03, y=1.0)
    fig.suptitle(fit_title(result, z, "Galaxy bias from the EPOCHS-v2 UVLF "
                           "fit"), fontsize=11, y=1.03)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(source, names, burnin, path, n_tau=50,
                     tau_change=0.01, check_every=50, n_points=30):
    """How close the chain is to the sampler's convergence criterion.

    Left: integrated autocorrelation time tau(N) per parameter, estimated
    from the first N steps of every walker, against the N / n_tau line.
    The criterion (``EmceeSampler``) is met once every tau lies below that
    line AND tau changed by < ``tau_change`` since the previous check
    ``check_every`` steps earlier. Right: walker traces per parameter and of
    log-probability, with the burn-in discarded from the posterior marked.

    ``source`` is an emcee HDF checkpoint path, or anything with emcee's
    ``get_chain()`` / ``get_log_prob()`` (a live sampler or backend).

    Returns
    -------
    dict
        ``n_steps``, ``tau`` (at the full length), ``length_ratio`` (=
        N / (n_tau * max tau); >= 1 needed), ``dtau`` (max fractional change
        since the previous check, NaN if the chain is shorter than
        ``check_every``) and ``converged``.
    """
    import emcee

    if isinstance(source, (str, Path)):
        source = emcee.backends.HDFBackend(str(source), read_only=True)
    chain = source.get_chain()             # (N, nwalkers, ndim)
    log_prob = source.get_log_prob()       # (N, nwalkers)
    n_steps = chain.shape[0]

    def tau_at(n):
        return emcee.autocorr.integrated_time(chain[:n], tol=0)

    n_min = min(n_steps, 50)
    ns = np.unique(np.geomspace(n_min, n_steps, n_points).astype(int))
    taus = np.array([tau_at(n) for n in ns])
    tau = taus[-1]
    length_ratio = n_steps / (n_tau * np.max(tau))
    if n_steps > check_every:
        tau_prev = tau_at(n_steps - check_every)
        dtau = float(np.max(np.abs(tau_prev - tau) / tau))
    else:
        dtau = np.nan
    converged = bool(length_ratio > 1 and dtau < tau_change)

    ndim = len(names)
    fig = plt.figure(figsize=(14, 2.0 * (ndim + 1) + 0.5))
    gs = fig.add_gridspec(ndim + 1, 2, width_ratios=[1.1, 1.4],
                          hspace=0.08, wspace=0.25)

    ax = fig.add_subplot(gs[:, 0])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, name in enumerate(names):
        ax.plot(ns, taus[:, j], "o-", ms=3, color=colors[j % len(colors)],
                label=LABELS.get(name, name))
    n_line = np.geomspace(ns[0], max(ns[-1], n_tau * np.max(tau)) * 1.5, 50)
    ax.plot(n_line, n_line / n_tau, "k--", lw=1.2,
            label=rf"$N/{n_tau}$ (need $\tau$ below)")
    ax.fill_between(n_line, 0, n_line / n_tau, color="tab:green", alpha=0.08,
                    lw=0)
    ax.axvline(n_steps, color="0.4", ls=":", lw=1)
    if length_ratio < 1:
        need = n_tau * np.max(tau)
        ax.axvline(need, color="tab:red", ls=":", lw=1)
        ax.text(need, np.min(taus) * 0.9,
                rf" $\gtrsim{need:.0f}$ steps needed", color="tab:red",
                rotation=90, va="bottom", ha="right", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("chain length per walker, $N$ [steps]")
    ax.set_ylabel(r"integrated autocorrelation time $\hat\tau$ [steps]")
    ax.legend(loc="upper left", fontsize=9)
    status = "CONVERGED" if converged else "NOT CONVERGED"
    dtau_txt = (f"{100 * dtau:.1f}% (need < {100 * tau_change:g}%)"
                if np.isfinite(dtau) else f"n/a (N < {check_every})")
    ax.text(0.97, 0.03,
            f"{status}\n"
            f"N = {n_steps} steps x {chain.shape[1]} walkers\n"
            rf"$N\,/\,({n_tau}\,\tau_{{\max}})$ = {length_ratio:.2f} (need > 1)"
            f"\n" rf"$\Delta\tau/\tau$ over last {check_every} steps = "
            + dtau_txt,
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox=dict(boxstyle="round", fc="white",
                      ec="tab:green" if converged else "tab:red"))
    ax.set_title(r"$\hat\tau$ is unreliable while $\hat\tau > N/50$",
                 fontsize=10)

    steps = np.arange(1, n_steps + 1)
    traces = [np.log10(chain[:, :, j]) if n in LOG10_DISPLAY
              else chain[:, :, j] for j, n in enumerate(names)] + [log_prob]
    ylabels = [LOG10_DISPLAY.get(n, LABELS.get(n, n)) for n in names] \
        + [r"$\ln p$"]
    for k, (trace, ylab) in enumerate(zip(traces, ylabels)):
        axt = fig.add_subplot(gs[k, 1])
        axt.plot(steps, trace, color="k", alpha=max(0.05, 3 / trace.shape[1]),
                 lw=0.5)
        if k == ndim:  # log-prob: zoom past the initial transient
            lo = np.percentile(trace[n_steps // 10:], 1)
            if np.max(trace) > lo:
                axt.set_ylim(lo, np.max(trace) + 0.1 * (np.max(trace) - lo))
        axt.axvspan(0, burnin, color="0.8", alpha=0.5, lw=0)
        axt.set_ylabel(ylab)
        axt.set_xlim(0, n_steps)
        if k < ndim:
            axt.tick_params(labelbottom=False)
        else:
            axt.set_xlabel("step")
        if k == 0:
            axt.set_title(f"walker traces (grey: burn-in, {burnin} steps, "
                          "discarded)", fontsize=10)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return dict(n_steps=n_steps, tau=tau, length_ratio=length_ratio,
                dtau=dtau, converged=converged)


PLOT_KINDS = ("corner", "uvlf_residuals", "sfe_mhalo", "muv_mhalo",
              "galaxy_bias", "convergence")
#: Made in addition to PLOT_KINDS when the fitted model has dust.
DUST_PLOT_KINDS = ("auv_mhalo",)


def plot_kinds(like):
    """Single-z plot names (with the dust plots if the fit has dust)."""
    return PLOT_KINDS + (DUST_PLOT_KINDS if fit_has_dust(like) else ())


def make_plots(result, burnin, chain_source, ctx, n_draws, grid_step=0.1):
    """Write the corner, UVLF + residuals, SFE-Mhalo, M_UV-Mhalo, galaxy
    bias and convergence plots (:data:`PLOT_KINDS`), and A_UV-Mhalo if the
    model has dust (:data:`DUST_PLOT_KINDS`).

    Returns the goodness-of-fit and convergence summaries.
    """
    a = ctx["args"]
    ref = ctx["ref"]
    lit = ctx.get("lit", [])
    plot_corner(result, ctx["shuntov"], a.outdir / "corner.pdf",
                header=(f"EPOCHS-v2 UVLF, $z = {a.z:g}$"
                        + literature_line(lit) + f"\nred: {ref}"
                        + (f" at $z = {a.z:g}$" if ref == "Shuntov+25"
                           else "")),
                fixed_txt="\n".join(fixed_lines(ctx["spec"], ctx["shuntov"],
                                                ref)))
    gof = plot_uvlf_residuals(
        result, ctx["like"], ctx["dataset"], ctx["data_all"], ctx["shuntov"],
        a.z, a.muv_max, a.outdir / "uvlf_residuals.pdf",
        n_draws=n_draws, seed=a.seed, grid_step=grid_step, spec=ctx["spec"],
        ref=ctx["ref"], lit=lit)
    common = dict(n_draws=n_draws, seed=a.seed, spec=ctx["spec"],
                  ref=ctx["ref"])
    fitted = [ctx["dataset"]] + [ds for ds, _ in lit]
    plot_sfe_mhalo(result, ctx["like"], fitted, ctx["shuntov"], a.z,
                   a.outdir / "sfe_mhalo.pdf", **common)
    plot_muv_mhalo(result, ctx["like"], fitted, ctx["shuntov"], a.z,
                   a.outdir / "muv_mhalo.pdf", **common)
    if fit_has_dust(ctx["like"]):
        plot_auv_mhalo(result, ctx["like"], fitted, ctx["shuntov"], a.z,
                       a.outdir / "auv_mhalo.pdf", **common)
    plot_galaxy_bias(result, ctx["like"], ctx["dataset"], ctx["shuntov"],
                     a.z, a.muv_max, a.outdir / "galaxy_bias.pdf",
                     grid_step=grid_step, **common)
    if chain_source is None:   # dynesty: no chain (see run_nested)
        return gof, None
    conv = plot_convergence(chain_source, result.names, burnin,
                            a.outdir / "convergence.pdf",
                            check_every=a.check_every)
    return gof, conv


class ConvergenceLog:
    """``EmceeSampler.run`` callback: append a convergence row to a text log.

    Called every ``--check-every`` steps, on the same steps as the sampler's
    own convergence check, and applies the same test: chain > n_tau * tau for
    every parameter AND max |delta tau / tau| < tau_change since the previous
    check. A row is written (and flushed) at every check, so the file can be
    followed with ``tail -f`` during a run. On a resumed run the first check
    has no previous tau, so delta tau is NaN there, as in the sampler.
    """

    def __init__(self, path, names, check_every, start_step, n_tau=50,
                 tau_change=0.01, start_note=""):
        import time
        self.path = Path(path)
        self.n_tau, self.tau_change = n_tau, tau_change
        self.prev_tau = None
        new = not self.path.exists() or self.path.stat().st_size == 0
        cols = (["time", "step"] + [f"tau_{n}" for n in names]
                + [f"N/({n_tau}tau_max)", "max_dtau/tau", "converged"])
        with open(self.path, "a") as fh:
            if new:
                fh.write(f"# fit_uvlf.py convergence log. Converged when "
                         f"N > {n_tau} tau for all parameters AND "
                         f"max|dtau/tau| < {tau_change:g} between checks "
                         f"{check_every} steps apart.\n")
                fh.write("# " + " ".join(cols) + "\n")
            fh.write(f"# run started {time.strftime('%Y-%m-%dT%H:%M:%S')} "
                     f"at step {start_step}, checks every {check_every} "
                     f"steps{start_note}\n")

    def __call__(self, sampler):
        import time
        n = sampler.iteration
        tau = sampler.get_autocorr_time(tol=0)
        if np.all(np.isfinite(tau)):
            ratio = n / (self.n_tau * np.max(tau))
            dtau = (np.max(np.abs(self.prev_tau - tau) / tau)
                    if self.prev_tau is not None else np.nan)
            converged = bool(np.all(self.n_tau * tau < n)
                             and dtau < self.tau_change)
            self.prev_tau = tau
        else:  # as in the sampler, a non-finite tau is skipped
            ratio, dtau, converged = np.nan, np.nan, False
        row = ([time.strftime("%Y-%m-%dT%H:%M:%S"), str(n)]
               + [f"{t:.2f}" for t in tau]
               + [f"{ratio:.3f}", f"{dtau:.4f}", str(converged)])
        with open(self.path, "a") as fh:
            fh.write(" ".join(row) + "\n")


def galfind_burn_thin(backend):
    """Burn-in and thinning as in galfind's ``MCMC_Fitter``.

    ``tau`` is the maximum over parameters of emcee's autocorrelation time,
    using emcee's strict estimate (which refuses a chain shorter than 50 tau).
    If that fails, galfind falls back to ``tau = N / 50``. The first
    ``int(2 * tau)`` steps of every walker are discarded and the rest thinned
    by ``int(tau / 2)`` (at least 1).

    Returns ``(tau_max, reliable, discard, thin)``.
    """
    n = backend.iteration
    try:
        tau_max = float(np.nanmax(backend.get_autocorr_time()))
        reliable = bool(np.isfinite(tau_max))
    except Exception:  # emcee.autocorr.AutocorrError: chain < 50 tau
        reliable = False
    if not reliable:
        # Also when tau is NaN (e.g. a short chain in which some walker never
        # moved, so its autocorrelation is 0/0).
        tau_max = n / 50
    discard = min(int(2 * tau_max), max(n - 1, 0))
    thin = max(int(tau_max / 2), 1)
    return tau_max, reliable, discard, thin


def result_from_checkpoint(path, params, converged=False):
    """Posterior from the emcee HDF checkpoint, burnt-in and thinned as in
    galfind (:func:`galfind_burn_thin`). Used for every fit: after a finished
    run, an interrupt, or when the checkpoint is already complete. Returns
    None if no step was saved.
    """
    import emcee
    from halogal.inference import InferenceResult

    backend = emcee.backends.HDFBackend(str(path), read_only=True)
    n = backend.iteration
    if n == 0:
        return None
    tau_max, reliable, discard, thin = galfind_burn_thin(backend)
    extras = {
        "autocorr_time": backend.get_autocorr_time(tol=0),  # per parameter
        "tau_max": tau_max,
        "tau_reliable": reliable,
        "acceptance_fraction": float(np.mean(backend.accepted / n)),
        "log_prob": backend.get_log_prob(discard=discard, thin=thin,
                                         flat=True),
        "burnin": discard,
        "thin": thin,
        "converged": bool(converged),
        "n_iterations": int(n),
        "nwalkers": int(backend.shape[0]),
    }
    return InferenceResult(
        names=params.names,
        samples=backend.get_chain(discard=discard, thin=thin, flat=True),
        parameter_set=params, extras=extras, backend="emcee")


SETTINGS_ATTR = "fit_uvlf_settings"      # JSON of run_settings()
CONVERGED_ATTR = "fit_uvlf_converged_at"  # step at which the run converged


def run_settings(args, params, dataset):
    """Everything that defines the posterior being sampled.

    A checkpoint is only resumed if these match exactly. Changing any of them
    for the same z must start a new chain (another ``--outdir``), or the old
    and new posteriors would be mixed. ``--seed``, ``--nsteps``,
    ``--check-every`` and ``--processes`` are free to change on a resume.
    """
    import hashlib
    import json

    h = hashlib.sha256()
    for arr in (dataset.x, dataset.data, dataset.sigma_low, dataset.sigma_upp):
        h.update(np.ascontiguousarray(arr, dtype=float).tobytes())
    settings = {
        "z": args.z,
        "muv_max": args.muv_max,
        "dMUV": dataset.dMUV,
        "hmf_points": args.hmf_points,
        "nwalkers": args.nwalkers,
        "free_priors": {p.name: repr(p.prior) for p in params.free},
        "fixed": {p.name: float(p.value) for p in params.fixed_params},
        "data_sha256": h.hexdigest(),
        "dust": dust_setting(args.dust),
    }
    if not args.satellites:  # only recorded when off, so older runs match
        settings["satellites"] = False
    settings.update(sigma_mh_settings(args))
    settings.update(sigma_min_settings(args))
    settings.update(tvir_min_settings(args))
    return json.loads(json.dumps(settings))  # normalise as stored


def sigma_min_settings(args):
    """Run-settings entry of a scatter floor (``--sigma-min`` > 0); empty
    without one, so the settings of runs made before the option match."""
    floor = float(getattr(args, "sigma_min", 0.0) or 0.0)
    return {"sigma_min": floor} if floor else {}


def tvir_min_settings(args):
    """Run-settings entry of ``--tvir-min``; empty without it, so the settings
    of runs made before the option match."""
    T = float(getattr(args, "tvir_min", 0.0) or 0.0)
    return {"tvir_min": T} if T else {}


def print_mh_min(args, zs):
    """Print the minimum halo mass of ``--tvir-min`` at each fitted z."""
    if not getattr(args, "tvir_min", 0.0):
        return
    from halogal.cosmology import virial_temperature_mass

    print(f"No galaxies in haloes below T_vir = {args.tvir_min:g} K "
          "(--tvir-min): log10(Mh_min/Msun) = " + ", ".join(
              f"{np.log10(virial_temperature_mass(args.tvir_min, z)):.2f} "
              f"(z = {z:g})" for z in zs))


def sigma_mh_settings(args):
    """Run-settings entry of a mass-dependent sigma_UV (``--sigma-mh``):
    its pivot halo mass and softplus width. Empty without it, so the settings of
    constant-scatter runs are those of runs made before the option."""
    if not getattr(args, "sigma_mh", False):
        return {}
    from halogal.config import (SIGMA_ANCHOR_LOGMH, SIGMA_LOGMH_PIVOT,
                                SIGMA_SOFTPLUS_WIDTH)

    # anchors: the line through the two anchors does not depend on the
    # pivot mass, which those runs recorded as 10.5 (the pivot until
    # 2026-12-16); they keep that record so they resume and rebuild
    pivot = (SIGMA_ANCHORS_RECORDED_PIVOT if args.sigma_mh == "anchors"
             else SIGMA_LOGMH_PIVOT)
    entry = {"logMh_pivot": pivot, "form": "softplus",
             "softplus_width": SIGMA_SOFTPLUS_WIDTH}
    if args.sigma_mh == "anchors":
        entry.update(parametrization="anchors",
                     anchor_logMh=list(SIGMA_ANCHOR_LOGMH))
    return {"sigma_mh": entry}


def prepare_checkpoint(path, settings, ndim):
    """Create or validate the checkpoint; return (steps done, converged).

    A new checkpoint is initialised and stamped with ``settings`` (as a
    file-level HDF5 attribute, which emcee's ``reset`` leaves alone). An
    existing one is resumed only if its stamped settings match, otherwise
    the script exits listing the differences. A checkpoint from before
    settings were stamped is adopted with a warning.
    """
    import json
    import h5py
    import emcee

    def stamp():
        with h5py.File(path, "a") as f:
            f.attrs[SETTINGS_ATTR] = json.dumps(settings)
            if CONVERGED_ATTR in f.attrs:
                del f.attrs[CONVERGED_ATTR]

    def fresh():
        emcee.backends.HDFBackend(str(path)).reset(settings["nwalkers"], ndim)
        stamp()
        return 0, False

    if not path.exists():
        return fresh()
    try:
        n = emcee.backends.HDFBackend(str(path), read_only=True).iteration
    except (KeyError, OSError):
        n = 0
    if n == 0:
        return fresh()

    with h5py.File(path, "r") as f:
        stored = f.attrs.get(SETTINGS_ATTR)
        converged_at = f.attrs.get(CONVERGED_ATTR)
    if stored is None:
        warnings.warn(
            f"{path} has {n} steps but no stored run settings (it predates "
            "this check). Adopting the current settings: make sure they are "
            "the ones it was run with, or delete it to start afresh.",
            RuntimeWarning)
        stamp()
        return n, False

    stored = json.loads(stored)
    diffs = [k for k in sorted(set(stored) | set(settings))
             if stored.get(k) != settings.get(k)]
    if diffs:
        lines = "\n".join(f"  {k}: checkpoint {stored.get(k)!r}  vs  now "
                          f"{settings.get(k)!r}" for k in diffs)
        raise SystemExit(
            f"Refusing to resume {path}: it was run with different "
            f"settings:\n{lines}\nUse another --outdir for these settings, "
            "or delete the checkpoint to start afresh.")
    converged = converged_at is not None and int(converged_at) == n
    return n, converged


INIT_ATTR = "fit_uvlf_init"  # how the walkers of a new chain were started


def initial_positions(mode, params, like, nwalkers, seed, scatter=1e-3,
                      max_tries=100):
    """Starting positions ``(nwalkers, ndim)`` for a NEW chain.

    ``"prior"``: independent draws from each free parameter's prior (uniform
    over the prior range for the default priors). Draws where the model gives
    a non-finite log-probability are redrawn, so no walker starts stuck.
    ``"fiducial"``: a Gaussian ball around the Shuntov+25 values (prior
    midpoint if outside the prior), of fractional width ``scatter``, clipped
    into the prior (``ParameterSet.initial``).
    """
    rng = np.random.default_rng(seed)
    if mode == "fiducial":
        return params.initial(nwalkers, rng=rng, scatter=scatter)
    if mode != "prior":
        raise ValueError(f"unknown init mode {mode!r}")

    def log_post(theta):
        lp = params.log_prior(theta)
        return lp + like.log_likelihood(params.to_dict(theta)) \
            if np.isfinite(lp) else -np.inf

    pos = np.empty((nwalkers, params.ndim))
    for i in range(nwalkers):
        for _ in range(max_tries):
            theta = np.array([p.prior.sample(rng) for p in params.free])
            if np.isfinite(log_post(theta)):
                pos[i] = theta
                break
        else:
            raise RuntimeError(
                f"no finite log-probability in {max_tries} prior draws for "
                f"walker {i}; check the priors")
    return pos


DATA_ARRAYS = ("MUV", "phi", "phi_err_low", "phi_err_upp")


def data_record(data_fit, muv_max):
    """The fitted UVLF points of a run (as passed to ``Dataset.uvlf``)."""
    rec = {k: np.asarray(data_fit[k], dtype=float) for k in DATA_ARRAYS}
    rec["dMUV"] = float(data_fit["dMUV"])
    rec["muv_max"] = np.nan if muv_max is None else float(muv_max)
    rec["source"] = DATA_FILE.name
    return rec


def write_data(path, rec):
    """Save the fitted points to the params file (group ``data``).

    Datasets ``MUV``, ``phi``, ``phi_err_low``, ``phi_err_upp`` (one entry
    per fitted bin); attributes ``dMUV`` (bin width), ``muv_max`` (the cut;
    NaN = none), ``source`` (data file) and ``n_points``.
    """
    import h5py

    with h5py.File(path, "a") as f:
        if "data" in f:
            del f["data"]
        grp = f.create_group("data")
        for k in DATA_ARRAYS + ("z",):
            if k in rec:   # z: redshift of each point, joint fits only
                grp.create_dataset(k, data=rec[k])
        grp.attrs["dMUV"] = rec["dMUV"]
        grp.attrs["muv_max"] = rec["muv_max"]
        grp.attrs["source"] = rec["source"]
        grp.attrs["n_points"] = len(rec["MUV"])


def read_data(path):
    """The ``data`` group of a params file, or None if absent."""
    import h5py

    if not Path(path).exists():
        return None
    with h5py.File(path, "r") as f:
        if "data" not in f:
            return None
        grp = f["data"]
        rec = {k: grp[k][()] for k in DATA_ARRAYS + ("z",) if k in grp}
        rec["dMUV"] = float(grp.attrs["dMUV"])
        rec["muv_max"] = float(grp.attrs["muv_max"])
    return rec


def data_matches(stored, current):
    """Same fitted points, bin width and cut (NaN cuts compare equal)."""
    keys = DATA_ARRAYS + ("z",)
    if any((k in stored) != (k in current)
           or (k in stored and not np.array_equal(stored[k], current[k]))
           for k in keys):
        return False
    return (stored["dMUV"] == current["dMUV"]
            and (stored["muv_max"] == current["muv_max"]
                 or (np.isnan(stored["muv_max"])
                     and np.isnan(current["muv_max"]))))


def checkpoint_state(path):
    """``(steps, stored settings or None)`` of an emcee checkpoint."""
    import json
    import h5py
    import emcee

    try:
        n = emcee.backends.HDFBackend(str(path), read_only=True).iteration
    except (KeyError, OSError):
        n = 0
    with h5py.File(path, "r") as f:
        stored = f.attrs.get(SETTINGS_ATTR)
    return n, (json.loads(stored) if stored is not None else None)


def choose_run_dir(fixed_dir, base, settings, data, sampler="emcee"):
    """Run folder within ``fixed_dir`` for these settings and data.

    Tries ``base`` (e.g. ``z=7``, or ``z=7+8+9`` for a joint fit), then
    ``<base>_2``, ``<base>_3``, ... and skips a folder
    whose ``params.h5`` holds different fitted data (:func:`data_matches`),
    or whose chain was run with different settings (:func:`run_settings`).
    It returns the first remaining folder, which either has no chain yet or
    a matching one (or one predating stored settings). So different data, a
    different M_UV cut, HMF grid or number of walkers each get their own
    folder instead of being refused.
    """
    k = 1
    while True:
        run_dir = fixed_dir / (base if k == 1 else f"{base}_{k}")
        stored_data = read_data(run_dir / "params.h5")
        if stored_data is not None and not data_matches(stored_data, data):
            print(f"  {run_dir.name}: fitted data differ")
            k += 1
            continue
        if sampler == "dynesty":
            n, stored = nested_state_summary(run_dir)
            if n is None:
                return run_dir, "new" if not run_dir.exists() else "existing"
        else:
            ck = run_dir / "chain.h5"
            if not ck.exists():
                return run_dir, "new" if not run_dir.exists() else "existing"
            n, stored = checkpoint_state(ck)
        if n == 0 or stored is None or stored == settings:
            return run_dir, "existing"
        diff = sorted(k_ for k_ in set(stored) | set(settings)
                      if stored.get(k_) != settings.get(k_))
        print(f"  {run_dir.name}: run settings differ ({', '.join(diff)})")
        k += 1


# ---------------------------------------------------------------------------
# Joint fit of several redshift bins with power-law evolution (--joint)
# ---------------------------------------------------------------------------
# Each free parameter A evolves as A(z) = A_0 ((1+z)/(1+z_p))^A_1, with the
# pivot z_p = --z-pivot (default 7, the lowest EPOCHS-v2 bin). A_0, the value
# at z_p, has the single-z prior of A (PRIORS); the exponent A_1 has
# EXPONENT_PRIOR (or --exponent-prior LO HI). For masses,
# log10 M(z) = logM_0 + logM_1 log10((1+z)/(1+z_p)).
# The default was Uniform(-5, 5) until 2026-11-28; runs made with it record
# that prior in their settings, so resume or rebuild them with
# --exponent-prior -5 5.
# Fixed parameters follow the Shuntov+25 linear evolution (--shuntov evo), or
# are constant in z (a --shuntov bin, or --fix NAME=VALUE). --no-evolve NAME
# keeps a free parameter constant in z (exponent fixed at 0).
#
# The SFE slopes are by default given instead through their values at the
# lowest and highest fitted redshift, z_lo and z_hi: the same power law,
# through those two points, with exponent
# log10(A(z_hi) / A(z_lo)) / log10((1+z_hi)/(1+z_lo)).
#   ANCHORED_SLOPES (a with --a-evolution anchored, the default; b with
#       --slope-evolution anchored): ``<x>_zlo`` = A(z_lo), ``<x>_zhi`` =
#       A(z_hi), each with the single-z prior (PRIORS).
#       The implied prior on the exponent peaks at 0 and, for a, is bounded
#       by +-ln(1.5/0.01)/ln(13.5/8) ~ +-9.6 for z = 7-12.5.
#   RATIO_SLOPES (b): ``b_zlo``, with the single-z prior, and the ratio
#       ``b_ratio`` = b(z_hi) / b(z_lo), with RATIO_PRIOR = Uniform(0, 1):
#       b can only fall with z (exponent <= 0), i.e. the high-mass
#       suppression of the SFE (feedback) weakens towards high z. As
#       b_ratio and b_zlo are independent and flat, the implied prior on
#       (b_zlo, b_zhi) has density ~ 1 / b_zlo over b_zhi <= b_zlo.
# As the law is monotonic, A(z) lies inside its prior at every
# z_lo <= z <= z_hi, not only at the fitted bins.
# ``--a-evolution pivot`` gives a the (a_0 = a(z_p), exponent a_1 ~
# EXPONENT_PRIOR) form instead; ``--slope-evolution anchored`` gives b the
# two-value form (b_zlo, b_zhi; no direction imposed); ``--slope-evolution
# pivot`` restores the (A_0, A_1) form for both slopes, whatever
# --a-evolution.
EXPONENT_PRIOR = Uniform(-10.0, 10.0)
RATIO_PRIOR = Uniform(0.0, 1.0)
ANCHORED_SLOPES = ("a", "b")   # a with --a-evolution anchored, b with
#                                --slope-evolution anchored
RATIO_SLOPES = ("b",)
SLOPE_EVOLUTION_CHOICES = ("linear", "ratio", "anchored", "pivot")
A_EVOLUTION_CHOICES = ("anchored", "pivot")
# The characteristic mass, when free, is by default (--Mc-evolution fixed)
# held at log10 Mc = MC_FIXED_LOGMC (--Mc-fixed) at z = MC_FIXED_Z, its own
# pivot whatever z_p, and evolves as Mc(z) = Mc(MC_FIXED_Z) [(1+z) / (1 +
# MC_FIXED_Z)]^logMc_1: logMc_0 is fixed and only the exponent logMc_1 ~
# EXPONENT_PRIOR is sampled. --Mc-evolution anchored gives it through its
# values at the lowest and highest fitted redshift, ``logMc_zlo`` and
# ``logMc_zhi``, each with the single-z prior of logMc, i.e. log10 M_c
# linear in t = log10((1+z)/(1+z_lo)) / log10((1+z_hi)/(1+z_lo)) (runs from
# 2026-12-02 to 2026-12-16); --Mc-evolution pivot a free ``logMc_0`` (at z_p)
# and ``logMc_1`` (runs before 2026-12-02). With --no-evolve logMc and
# --Mc-evolution fixed, Mc is held at MC_FIXED_LOGMC at every z (logMc_0
# fixed, logMc_1 = 0: nothing of Mc is sampled; the zero-exponent case of
# the evolving model); with anchored or pivot, logMc_0 (at z_p) is free and
# constant in z (runs before 2026-12-16). --Mc-evolution vcirc fixes logMc_0
# as "fixed" does, but derives the exponent, eps0_1 / a(z) - 3/2, instead of
# sampling it (ModelParametrization's knee_vcirc).
ANCHORED_MASSES = ("logMc",)
MC_EVOLUTION_CHOICES = ("fixed", "anchored", "pivot", "vcirc")
MC_FIXED_Z = 7.0
MC_FIXED_LOGMC = 11.8
# With --sigma-mh anchors the two sigma_UV anchors by default (--sigma-evolution
# shared) are given at z_p and share one exponent, sigma_UV_1, so a flat
# prior on them bounds sigma_UV only at z_p. --sigma-evolution anchored gives
# each through its values at z_lo and z_hi (sigma_UV_Mlo_zlo, sigma_UV_Mlo_zhi,
# sigma_UV_Mhi_zlo, sigma_UV_Mhi_zhi), each with the sigma_UV prior: each
# anchor is then monotonic in z between its two values, and the line between
# the anchors is too in log10 Mh, so sigma_UV(Mh, z) stays inside the prior
# (e.g. --sigma-prior 1e-3 1.5) over the whole box SIGMA_ANCHOR_LOGMH x
# [z_lo, z_hi]. Its mass slope then evolves with z too.
# --sigma-evolution vcirc (--sigma-mh slope): sigma_UV_0 at z = SIGMA_VCIRC_Z,
# linear in log10 v_c with slope SIGMA_VC_SLOPE (ModelParametrization's
# sigma_vcirc).
# duty (--sigma-mh slope, --Mc-evolution vcirc): derived from the feedback mass
# loading, with the duty cycle SIGMA_DUTY (ModelParametrization's sigma_duty).
SIGMA_EVOLUTION_CHOICES = ("shared", "anchored", "linear", "powerlaw", "vcirc",
                           "duty", "log1pz")
SIGMA_VCIRC_Z = 7.0
# Valid --sigma-evolution per scatter form, the first the default: anchors
# (shared, anchored), --sigma-mh slope (linear, powerlaw, vcirc), constant sigma_UV
# (powerlaw, linear).
SIGMA_EVOLUTION_FORMS = {"anchors": ("shared", "anchored"),
                         "slope": ("linear", "powerlaw", "vcirc", "duty", "log1pz"),
                         None: ("powerlaw", "linear")}
# Redshift evolution of the joint fits (--evolution): 'powerlaw' (the
# default) gives power laws in (1 + z). 'linear' (opt-in) makes eps0, Mc and
# sigma_UV, when they evolve, linear in
# 1 + z about the pivot z_p, A(z) = A(z_p) + A_d1pz [(1 + z)/(1 + z_p) - 1],
# sampling ``<x>_0`` = A(z_p) (single-z prior) and ``<x>_d1pz`` (D1PZ_PRIOR,
# --d1pz-prior). It acts on log10 for eps0 and the masses (log10 eps0(z) =
# log10 eps0(z_p) + eps0_d1pz [(1+z)/(1+z_p) - 1]; log10 Mc likewise, from
# 11.8 at z = 7 with --Mc-evolution fixed), on the value for sigma_UV (the
# mass slope of a --sigma-mh scatter is constant in z). The SFE slopes keep
# their anchored forms: a through --a-evolution (default a(z_lo), a(z_hi)),
# b through --slope-evolution (default ratio: b(z_lo), b(z_hi)/b(z_lo)).
EVOLUTION_CHOICES = ("linear", "powerlaw")
#: Flat prior on the slopes A_d1pz of --evolution linear: the change of A (dex
#: for eps0 and Mc, mag for sigma_UV) per unit (1 + z)/(1 + z_p), i.e. from
#: z_p to where 1 + z has doubled; +-10 changes A by up to +-6.9 between
#: z = 7 and 12.5
D1PZ_PRIOR = Uniform(-10.0, 10.0)
#: --sigma-evolution linear: flat prior on sigma_UV_d1pz (mag)
SIGMA_D1PZ_PRIOR = D1PZ_PRIOR
JOINT_DIR = "joint_powerlaw"   # subfolder of output_root() for joint fits
JOINT_PLOT_KINDS = ("uvlf_residuals", "sfe_mhalo", "muv_mhalo", "galaxy_bias")


def shuntov_linear_coeffs(source):
    """Shuntov+25 as linear-law coefficients ``{d_<x>_dz: .., C_<x>: ..}``:
    their evolution (``evo``), or a bin's values held constant in z."""
    from halogal.config import DEFAULT_REDSHIFT_EVOLUTION

    if source == "evo":
        return dict(DEFAULT_REDSHIFT_EVOLUTION)
    vals = shuntov25_values(0.0, source)
    out = {}
    for _, sample, _, slope, offset in HOD_PARAM_SPEC:
        out[slope], out[offset] = 0.0, vals[sample]
    return out


def joint_reference(z, source):
    """Shuntov+25 reference for a joint fit, at z: their sampling-space
    values (used by the plot labels and fixed boxes) together with their
    linear-law coefficients. In ``powerlaw`` mode a parameter without
    power-law coefficients follows the linear law, so this dict makes the
    joint model reproduce Shuntov+25 exactly."""
    return {**shuntov25_values(z, source), **shuntov_linear_coeffs(source)}


def shuntov_powerlaw(source, zs, z_pivot):
    """Power-law approximation of Shuntov+25 over the fitted redshifts:
    ``{<x>_0, <x>_1}`` per parameter. ``<x>_0`` is their value at the pivot;
    ``<x>_1`` the least-squares slope of log A (log M for masses) against
    log10((1+z)/(1+z_p)) through the pivot (0 if A <= 0 somewhere). Also
    ``{<x>_zlo, <x>_zhi}``, their values at the lowest and highest of
    ``zs`` (the two-anchor form), and ``<x>_ratio`` = ``<x>_zhi / <x>_zlo``
    (NaN for masses). Used as the corner-plot reference and the
    'fiducial' walker start."""
    x = np.log10((1 + np.asarray(zs, float)) / (1 + z_pivot))
    at_pivot = shuntov25_values(z_pivot, source)
    out = {}
    for _, sample, is_log, _, _ in HOD_PARAM_SPEC:
        vals = np.array([shuntov25_values(z, source)[sample] for z in zs])
        amp = at_pivot[sample]
        if is_log:
            y = vals - amp
        elif np.all(vals > 0) and amp > 0:
            y = np.log10(vals / amp)
        else:
            y = np.zeros_like(x)
        out[f"{sample}_0"] = amp
        out[f"{sample}_1"] = (float(np.sum(x * y) / np.sum(x * x))
                              if np.any(x != 0) else 0.0)
        # linear form: dA/d[(1+z)/(1+z_p)] (in log10 for the masses and
        # eps0), least squares through the pivot
        dzs = (1 + np.asarray(zs, float)) / (1 + z_pivot) - 1
        if sample in LINEAR_IN_LOG10:
            dy = (np.log10(vals / amp) if np.all(vals > 0) and amp > 0
                  else np.zeros_like(dzs))
        else:
            dy = vals - amp
        out[f"{sample}_d1pz"] = (float(np.sum(dzs * dy) / np.sum(dzs * dzs))
                               if np.any(dzs != 0) else 0.0)
        out[f"{sample}_zlo"] = float(vals[np.argmin(zs)])
        out[f"{sample}_zhi"] = float(vals[np.argmax(zs)])
        out[f"{sample}_ratio"] = (
            out[f"{sample}_zhi"] / out[f"{sample}_zlo"]
            if not is_log and out[f"{sample}_zlo"] > 0 else np.nan)
    return out


def build_joint_parameters(spec, source, zs, z_pivot, no_evolve=(),
                           exponent_prior=None, priors=None,
                           slope_evolution="ratio", mc_evolution="fixed",
                           sigma_evolution="shared", a_evolution="anchored",
                           mc_fixed=MC_FIXED_LOGMC, evolution="powerlaw",
                           d1pz_prior=None, f_duty=None,
                           sigma_uv0=SIGMA_UV0):
    """ParameterSet of a joint power-law fit, and the role of each name.

    Free parameters (not in ``spec``): ``<x>_0`` with prior ``priors[x]``
    (default :data:`PRIORS`) and
    ``<x>_1`` with EXPONENT_PRIOR (fixed at 0 if in ``no_evolve``); with
    ``--sigma-mh anchors`` the free sigma_UV anchors get only ``<x>_0`` and
    share the one exponent ``sigma_UV_1`` (fixed at 0 if ``sigma_UV`` is in
    ``no_evolve``), or, with ``sigma_evolution="anchored"``
    (``--sigma-evolution anchored``), are each given through their values at
    min(zs) and max(zs), ``<x>_zlo`` and ``<x>_zhi``, both with prior
    ``priors[x]`` (no exponent). Free
    SFE slopes that evolve are instead given through their values at
    min(zs) and max(zs) (see :func:`slope_form`): ``<x>_zlo`` and
    ``<x>_zhi``, both with prior ``priors[x]`` (anchored), or ``<x>_zlo``,
    with prior ``priors[x]``, and ``<x>_ratio`` = A(max zs) / A(min zs),
    with RATIO_PRIOR (ratio). With ``evolution="linear"``
    (``--evolution linear``) the exponents ``<x>_1`` are replaced by the
    slopes ``<x>_d1pz`` (dA/d[(1+z)/(1+z_p)], with ``d1pz_prior``, default D1PZ_PRIOR), and a
    --sigma-mh slope is constant in z. (The default here is "powerlaw", so
    callers rebuilding earlier runs get their forms.) A free logMc with
    ``mc_evolution="fixed"``
    gets ``logMc_0`` fixed at ``mc_fixed`` (log10 Mc at MC_FIXED_Z, its
    own pivot: see :func:`joint_pivots`) and ``logMc_1`` with
    EXPONENT_PRIOR; with ``mc_evolution="vcirc"`` only that fixed
    ``logMc_0``, its exponent being derived (:func:`mc_vcirc`). With
    ``sigma_evolution="vcirc"`` the scatter gets only ``sigma_UV_0`` (at
    SIGMA_VCIRC_Z; :func:`sigma_vcirc`) and its slope with circular velocity,
    ``dsigma_UV_dlogvc``, with SIGMA_VC_SLOPE_PRIOR; with ``"duty"``
    ``sigma_UV_0`` (a constant term) and ``f_duty``, fixed at the arguments
    ``sigma_uv0`` and ``f_duty`` or, if None, free with prior
    ``priors["sigma_UV"]`` and F_DUTY_PRIOR. Fixed
    ones: their linear-law coefficients, the Shuntov+25 ones (``None`` in
    ``spec``) or slope 0 and the explicit value. Walkers start at
    :func:`shuntov_powerlaw` where inside the prior.

    Returns ``(ParameterSet, roles)``, with ``roles[name] = (hod_name,
    method)`` for every fixed name (method as recorded in params.h5).
    """
    start = shuntov_powerlaw(source, zs, z_pivot)
    linear = shuntov_linear_coeffs(source)
    params, roles = [], {}
    # --sigma-mh anchors: the free anchors get only their value at z_p and
    # share the exponent of sigma_UV as a whole (added after the loop), or
    # with --sigma-evolution anchored each is given at z_lo and z_hi
    anchors_mode = getattr(spec, "sigma_mh", None) == "anchors"
    sigma_z_anchored = (anchors_mode and sigma_evolution == "anchored"
                        and "sigma_UV" not in no_evolve)
    shared = anchors_mode and not sigma_z_anchored
    shared_used = False
    # --sigma-evolution linear: sigma_UV linear in 1+z about z_p and its mass
    # slope (if any) constant in z
    sigma_linear = sigma_evolution == "linear" and not anchors_mode
    sigma_vc = sigma_evolution == "vcirc" and not anchors_mode
    # --sigma-evolution log1pz: the same, but linear in log10(1+z)
    sigma_log = sigma_evolution == "log1pz" and not anchors_mode
    start = {**start, SIGMA_Z_SLOPE: 0.0}
    linear_z = evolution == "linear"
    d1pz_prior = D1PZ_PRIOR if d1pz_prior is None else d1pz_prior
    exp_prior = EXPONENT_PRIOR if exponent_prior is None else exponent_prior
    for _, sample, _, slope, offset in HOD_PARAM_SPEC:
        if sample not in fit_names(spec):
            continue
        if sample in spec:
            value = spec[sample]
            if value is None:
                method = shuntov_method(source)
                coeffs = (linear[slope], linear[offset])
            else:
                method, coeffs = "explicit", (0.0, value)
            for name, v in zip((slope, offset), coeffs):
                params.append(Parameter(name, fixed=True, value=v))
                roles[name] = (sample, method)
            continue
        amp_prior = (PRIORS if priors is None else priors)[sample]
        form = ("anchored" if sigma_z_anchored and sample in SIGMA_ANCHORS
                else slope_form(sample, slope_evolution, no_evolve,
                                mc_evolution, a_evolution))
        if form is not None:
            second = (f"{sample}_zhi", amp_prior) if form == "anchored" \
                else (f"{sample}_ratio", RATIO_PRIOR)
            for name, prior in ((f"{sample}_zlo", amp_prior), second):
                ok = np.isfinite(prior.logpdf(start[name]))
                params.append(Parameter(name, prior,
                                        value=start[name] if ok else None))
            continue
        amp, exp = f"{sample}_0", f"{sample}_1"
        if sigma_evolution == "duty" and sample in ("sigma_UV", SIGMA_SLOPE):
            if sample == "sigma_UV":   # a constant and the duty cycle
                ok = np.isfinite(amp_prior.logpdf(start[amp]))
                if sigma_uv0 is None:
                    params.append(Parameter(amp, amp_prior,
                                            value=start[amp] if ok else None))
                else:
                    params.append(Parameter(amp, fixed=True,
                                            value=float(sigma_uv0)))
                    roles[amp] = (sample, "sigma_uv0")
                if f_duty is None:
                    params.append(Parameter(SIGMA_DUTY, F_DUTY_PRIOR,
                                            value=0.2))
                else:
                    params.append(Parameter(SIGMA_DUTY, fixed=True,
                                            value=float(f_duty)))
                    roles[SIGMA_DUTY] = (sample, "f_duty")
            continue
        if shared and sample in SIGMA_ANCHORS:
            ok = np.isfinite(amp_prior.logpdf(start[amp]))
            params.append(Parameter(amp, amp_prior,
                                    value=start[amp] if ok else None))
            shared_used = True
            continue
        # the evolving coefficient: A_d1pz (--evolution linear) or the
        # exponent of (1 + z); fixed at 0 for a parameter constant in z
        if linear_z or (sigma_linear and sample == "sigma_UV"):
            evo, evo_prior = f"{sample}_d1pz", d1pz_prior
        elif sigma_log and sample == "sigma_UV":
            evo, evo_prior = SIGMA_Z_SLOPE, SIGMA_Z_SLOPE_PRIOR
        else:
            evo, evo_prior = exp, exp_prior
        if sigma_vc and sample == "sigma_UV":
            # its evolution follows from the v_c slope: no parameter
            if sample in no_evolve:
                raise SystemExit("--no-evolve sigma_UV contradicts "
                                 "--sigma-evolution vcirc")
            ok = np.isfinite(amp_prior.logpdf(start[amp]))
            params.append(Parameter(amp, amp_prior,
                                    value=start[amp] if ok else None))
            continue
        if sigma_vc and sample == SIGMA_SLOPE:   # per dex of v_c instead
            params.append(Parameter(SIGMA_VC_SLOPE, SIGMA_VC_SLOPE_PRIOR,
                                    value=3 * start[amp]))
            continue
        if (linear_z or sigma_linear or sigma_log) and sample == SIGMA_SLOPE:
            # the mass slope of the scatter is constant in z
            ok = np.isfinite(amp_prior.logpdf(start[amp]))
            params.append(Parameter(amp, amp_prior,
                                    value=start[amp] if ok else None))
            params.append(Parameter(evo, fixed=True, value=0.0))
            roles[evo] = (sample, "sigma_log" if sigma_log
                          else "sigma_linear")
            continue
        if sample in ANCHORED_MASSES and mc_evolution == "vcirc":
            # the exponent is derived from eps0_1 and a: no parameter
            if sample in no_evolve:
                raise SystemExit("--no-evolve logMc contradicts "
                                 "--Mc-evolution vcirc")
            params.append(Parameter(amp, fixed=True, value=float(mc_fixed)))
            roles[amp] = (sample, "Mc_vcirc")
            continue
        if sample in ANCHORED_MASSES and mc_evolution == "fixed":
            # the value at MC_FIXED_Z is fixed, only its evolution is free;
            # with --no-evolve logMc that is 0 too (Mc constant)
            params.append(Parameter(amp, fixed=True, value=float(mc_fixed)))
            roles[amp] = (sample, "Mc_fixed")
            if sample in no_evolve:
                params.append(Parameter(evo, fixed=True, value=0.0))
                roles[evo] = (sample, "no_evolve")
            else:
                ok = np.isfinite(evo_prior.logpdf(start[evo]))
                params.append(Parameter(evo, evo_prior,
                                        value=start[evo] if ok else None))
            continue
        for name, prior in ((amp, amp_prior), (evo, evo_prior)):
            if name == evo and sample in no_evolve:
                params.append(Parameter(name, fixed=True, value=0.0))
                roles[name] = (sample, "no_evolve")
                continue
            ok = np.isfinite(prior.logpdf(start[name]))
            params.append(Parameter(name, prior,
                                    value=start[name] if ok else None))
    if shared_used:
        name = "sigma_UV_1"
        if "sigma_UV" in no_evolve:
            params.append(Parameter(name, fixed=True, value=0.0))
            roles[name] = ("sigma_UV", "no_evolve")
        else:
            ok = np.isfinite(exp_prior.logpdf(start[name]))
            params.append(Parameter(name, exp_prior,
                                    value=start[name] if ok else None))
    if not params or all(p.fixed for p in params):
        raise SystemExit("Every parameter is fixed: nothing to fit.")
    return ParameterSet(params), roles


def slope_form(sample, slope_evolution, no_evolve=(),
               mc_evolution="fixed", a_evolution="anchored"):
    """How free parameter ``sample`` of a joint fit evolves, if through its
    values at the lowest and highest fitted redshift: ``"anchored"``
    (``<x>_zlo``, ``<x>_zhi``), ``"ratio"`` (``<x>_zlo``, ``<x>_ratio``) or
    ``None`` (``<x>_0``, ``<x>_1``) -- see ``--slope-evolution``,
    ``--a-evolution`` and, for logMc, ``--Mc-evolution``."""
    if sample in no_evolve:
        return None
    if sample in ANCHORED_MASSES:
        return "anchored" if mc_evolution == "anchored" else None
    if sample == "a" and slope_evolution in ("linear", "ratio", "anchored"):
        return "anchored" if a_evolution == "anchored" else None
    if slope_evolution in ("pivot", "linear"):   # b: (b_0, b_1 or b_d1pz)
        return None
    if slope_evolution == "ratio" and sample in RATIO_SLOPES:
        return "ratio"
    return "anchored" if sample in ANCHORED_SLOPES else None


def anchored_names(params):
    """HOD sampling names given by their values at both anchor redshifts
    (``<x>_zlo``, ``<x>_zhi``) in ``params``."""
    return [n[:-len("_zhi")] for n in params.names if n.endswith("_zhi")]


def ratio_names(params):
    """HOD sampling names given by their value at the lowest anchor and a
    ratio (``<x>_zlo``, ``<x>_ratio``) in ``params``."""
    return [n[:-len("_ratio")] for n in params.names if n.endswith("_ratio")]


def mc_fixed_value(params):
    """log10 Mc at MC_FIXED_Z of a joint fit with ``--Mc-evolution fixed``
    (``logMc_0`` fixed; ``logMc_1`` free, or 0 with ``--no-evolve
    logMc``) or ``vcirc`` (no ``logMc_1``), else None. (No other joint fit fixes ``logMc_0``: ``--fix
    logMc`` fixes the linear-law coefficients.)"""
    fixed = {p.name: p.value for p in params.fixed_params}
    if "logMc_0" in fixed:
        return float(fixed["logMc_0"])
    return None


def mc_vcirc(params):
    """Whether a joint fit derives the Mc exponent from eps0 and a
    (``--Mc-evolution vcirc``): ``logMc_0`` without an evolution
    coefficient. The ``knee_vcirc`` of ModelParametrization."""
    names = {p.name for p in params.parameters}
    return "logMc_0" in names and not names & {"logMc_1", "logMc_d1pz"}


def sigma_vcirc(params):
    """Whether the scatter of a joint fit is linear in log10 of the circular
    velocity (``--sigma-evolution vcirc``), i.e. has the slope
    SIGMA_VC_SLOPE. The ``sigma_vcirc`` of ModelParametrization."""
    return any(p.name == SIGMA_VC_SLOPE for p in params.parameters)


def sigma_log1pz(params):
    """Whether the scatter of a joint fit is linear in log10(1 + z)
    (``--sigma-evolution log1pz``), i.e. has the slope SIGMA_Z_SLOPE."""
    return any(p.name == SIGMA_Z_SLOPE for p in params.parameters)


def sigma_duty(params):
    """Whether the scatter of a joint fit is a constant in quadrature with a term set by the
    feedback mass loading and a duty cycle (``--sigma-evolution duty``), i.e. has the parameter
    SIGMA_DUTY. The ``sigma_duty`` of ModelParametrization."""
    return any(p.name == SIGMA_DUTY for p in params.parameters)


def duty_fixed(params):
    """``{name: value}`` of the fixed scatter parameters of a joint fit with
    ``--sigma-evolution duty`` (``--f-duty``, ``--sigma-uv0``), else empty."""
    return {p.name: float(p.value) for p in params.fixed_params
            if sigma_duty(params) and p.name in (SIGMA_DUTY, "sigma_UV_0")}


def joint_pivots(params):
    """Parameters of a joint fit normalised at a redshift of their own,
    ``{name: z}`` (the ``pivots`` of ModelParametrization): logMc at
    MC_FIXED_Z with ``--Mc-evolution fixed`` or ``vcirc``, and sigma_UV at
    SIGMA_VCIRC_Z with ``--sigma-evolution vcirc`` or ``log1pz``, else none."""
    return {**({} if mc_fixed_value(params) is None
               else {"logMc": MC_FIXED_Z}),
            **({"sigma_UV": SIGMA_VCIRC_Z}
               if sigma_vcirc(params) or sigma_log1pz(params) else {})}


def linear_names(params):
    """HOD sampling names linear in 1+z (``<x>_0``, ``<x>_d1pz``) in
    ``params``."""
    return [n[:-len("_d1pz")] for n in params.names if n.endswith("_d1pz")]


def anchor_label(params, evolution="powerlaw"):
    """Folder-label suffix of a joint fit: ``_evo=linear`` with
    ``--evolution linear``, then the anchored and ratio parameters in
    ``params``, e.g. ``_anchored=a_ratio=b``, then (power-law evolution
    only) the parameters linear in 1+z (``_linear=sigma_UV``) and, with
    ``--Mc-evolution fixed``, ``_logMcz7=11.8`` (``vcirc``:
    ``_logMcz7=11.8_Mc=vcirc``), and ``_sigma=vcirc`` (``duty``) with
    ``--sigma-evolution vcirc`` (``duty``, then
    ``_fduty=0.5_sigmaUV0=0.3`` if fixed). Empty for none. The default
    ``evolution`` names earlier runs as they were."""
    mc = mc_fixed_value(params)
    linear_z = evolution == "linear"
    return ("_evo=linear" if linear_z else "") + "".join(
        f"_{kind}={'+'.join(names)}" for kind, names in (
            ("anchored", anchored_names(params)),
            ("ratio", ratio_names(params)),
            ("linear", [] if linear_z else linear_names(params)))
        if names) + ("" if mc is None else f"_logMcz{MC_FIXED_Z:g}={mc:g}") + (
            "_Mc=vcirc" if mc_vcirc(params) else "") + (
            "_sigma=vcirc" if sigma_vcirc(params) else
            "_sigma=log1pz" if sigma_log1pz(params) else
            "_sigma=duty" if sigma_duty(params) else "") + (
            "".join(f"_{tag}={duty_fixed(params)[n]:g}" for n, tag in (
                (SIGMA_DUTY, "fduty"), ("sigma_UV_0", "sigmaUV0"))
                if n in duty_fixed(params)))


def joint_params_record(params, roles, zs, z_pivot, source):
    """JSON-ready record of a joint fit's fixed values and priors (layout of
    :func:`params_record`, plus ``model``, ``z_pivot`` and, for a parameter
    with a pivot of its own, ``z_pivot_<name>``)."""
    import json

    params_fixed = {p.name: float(p.value) for p in params.fixed_params}

    def where(name):
        hod, method = roles[name]
        if method == "explicit":
            return f"--fix {hod} (constant in z)"
        if method == "no_evolve":
            return f"--no-evolve {hod} (exponent 0)"
        if method == "sigma_linear":
            return ("--sigma-evolution linear (mass slope of sigma_UV "
                    "constant in z)")
        if method == "sigma_log":
            return ("--sigma-evolution log1pz (mass slope of sigma_UV "
                    "constant in z)")
        if method == "f_duty":
            return f"--f-duty {params_fixed[name]:g} (constant in z)"
        if method == "sigma_uv0":
            return f"--sigma-uv0 {params_fixed[name]:g} (constant in z)"
        if method == "Mc_fixed":
            return (f"--Mc-evolution fixed (log10 Mc at z = {MC_FIXED_Z:g}; "
                    "exponent free)")
        if method == "Mc_vcirc":
            return (f"--Mc-evolution vcirc (log10 Mc at z = {MC_FIXED_Z:g}; "
                    "exponent = eps0_1 / a(z) - 3/2)")
        return ("Shuntov+25 linear evolution" if source == "evo"
                else f"Shuntov+25 z~{source[1:]} bin, constant in z")

    record = {
        "z": [float(z) for z in zs],
        "model": "powerlaw",
        "z_pivot": float(z_pivot),
        **{f"z_pivot_{k}": v for k, v in joint_pivots(params).items()},
        **({"z_lo": float(min(zs)), "z_hi": float(max(zs))}
           if anchored_names(params) or ratio_names(params) else {}),
        "masses": "log10(M / Msun)",
        "fixed": {p.name: {"value": float(p.value),
                           "method": roles[p.name][1],
                           "source": where(p.name)}
                  for p in params.fixed_params},
        "priors": {p.name: _prior_record(p.prior) for p in params.free},
    }
    return json.loads(json.dumps(record))


def joint_run_settings(args, params, datasets, zs=None):
    """:func:`run_settings` of a joint fit: everything defining its
    posterior (redshifts, pivot, cut, grid, walkers, priors, fixed values,
    and a hash of the fitted EPOCHS-v2 data of every bin). ``zs``: every
    fitted redshift (default ``args.redshifts``, the EPOCHS-v2 bins; with
    ``--bouwens21`` etc. also their bins without EPOCHS-v2 data)."""
    import hashlib
    import json

    h = hashlib.sha256()
    for d in datasets:
        for arr in (np.atleast_1d(d.z), d.x, d.data, d.sigma_low,
                    d.sigma_upp):
            h.update(np.ascontiguousarray(arr, dtype=float).tobytes())
    settings = {
        "model": "powerlaw",
        "z": [float(z) for z in (args.redshifts if zs is None else zs)],
        "z_pivot": args.z_pivot,
        "muv_max": args.muv_max,
        "dMUV": datasets[0].dMUV,
        "hmf_points": args.hmf_points,
        "nwalkers": args.nwalkers,
        "free_priors": {p.name: repr(p.prior) for p in params.free},
        "fixed": {p.name: float(p.value) for p in params.fixed_params},
        "data_sha256": h.hexdigest(),
        "dust": dust_setting(args.dust),
    }
    if not args.satellites:  # only recorded when off, so older runs match
        settings["satellites"] = False
    settings.update(sigma_mh_settings(args))
    settings.update(sigma_min_settings(args))
    settings.update(tvir_min_settings(args))
    if getattr(args, "evolution", "powerlaw") == "linear":
        settings["evolution"] = "linear"   # (absent: power laws, older runs)
    if joint_pivots(params):   # only recorded when used, so older runs match
        settings["pivots"] = joint_pivots(params)
    if mc_vcirc(params):
        settings["Mc_evolution"] = "vcirc"
    if sigma_vcirc(params):
        settings["sigma_evolution"] = "vcirc"
    if sigma_log1pz(params):
        settings["sigma_evolution"] = "log1pz"
    if sigma_duty(params):
        settings["sigma_evolution"] = "duty"
        # the form of the scatter, so that runs of its earlier versions (a
        # linear sum, or the mass loading at every halo mass) are not resumed
        settings["sigma_UV_0_sum"] = "quadrature"
        settings["mass_loading"] = "Mh < Mc(z)"
    return json.loads(json.dumps(settings))


def joint_fixed_lines(spec, source, ref, no_evolve):
    """Fixed parameters of a joint fit, one line each, for the plots."""
    lines = [(f"{LABELS[n]}: {ref} z-evolution" if source == "evo"
              else f"{LABELS[n]} = {shuntov25_values(0, source)[n]:.2f} "
                   f"({ref})") if v is None
             else f"{LABELS[n]} = {v:g}" for n, v in spec.items()]
    lines += [f"{LABELS[n]}: free, constant in z" for n in no_evolve]
    return lines + satellite_lines(spec)


def plot_params_vs_z(result, like, zs, source, ref, path, n_draws=200,
                     seed=0, gof=None):
    """Each power-law parameter against z: posterior median and 16-84% band
    over the fitted range (extended by 0.5 either side), the Shuntov+25
    evolution, the fitted bin centres and the pivot, with the exponent's
    posterior quoted per panel."""
    par = like.parametrization
    model_of = {sample: (model, is_log)
                for model, sample, is_log, _, _ in HOD_PARAM_SPEC}
    anchors_mode = getattr(par, "sigma_anchors", False)
    shown = [sample for _, sample, *_ in HOD_PARAM_SPEC
             if (any(f"{sample}{s}" in result.parameter_set.names
                     for s in ("_0", "_1", "_zlo"))
                 or (sample == "logMc" and par.knee_vcirc)
                 or (sample == "sigma_UV" and par.sigma_duty))
             # with anchors, sigma_UV_1 is their shared exponent
             and not (anchors_mode and sample == "sigma_UV")]
    z_grid = np.linspace(min(zs) - 0.5, max(zs) + 0.5, 56)

    def curves(named):
        rows = [par.params_for_redshift(named, z) for z in z_grid]
        out = {}
        for sample in shown:
            model, is_log = model_of[sample]
            if sample in SIGMA_ANCHORS:   # converted to sigma_UV + slope
                logm = SIGMA_ANCHOR_LOGMH[SIGMA_ANCHORS.index(sample)]
                v = np.array([sigma_line_at(r, logm) for r in rows])
            elif sample == "sigma_UV" and par.sigma_duty:   # at 10^10.5
                v = np.array([np.hypot(
                    r[model], 0.0 if r[SIGMA_DUTY] is None else duty_cycle_scatter(
                        10 ** SIGMA_LOGMH_PIVOT, r["a"], r["Mload"],
                        r[SIGMA_DUTY], Mknee=r["Mc"])) for r in rows])
            else:
                v = np.array([r[model] for r in rows])
            out[sample] = np.log10(v) if is_log else v
        return out

    draws = [curves(d) for d in posterior_draws(result, n_draws, seed)]
    med = curves(result.median_params())
    refc = curves(joint_reference(zs[0], source))
    quant = result.parameter_set.names

    ncol = min(3, len(shown))
    nrow = int(np.ceil(len(shown) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.8 * nrow),
                             squeeze=False)
    for ax, sample in zip(axes.flat, shown):
        lo, hi = np.percentile([d[sample] for d in draws], [16, 84], axis=0)
        ax.fill_between(z_grid, lo, hi, color="tab:blue", alpha=0.3, lw=0,
                        label="posterior 16-84%")
        ax.plot(z_grid, med[sample], color="tab:blue", lw=2,
                label="posterior median")
        ax.plot(z_grid, refc[sample], color="tab:red", ls="--", lw=1.5,
                label=ref)
        for z in zs:
            ax.axvline(z, color="0.85", lw=0.8, zorder=0)
        exp = f"{sample}_1"
        shared_exp = (anchors_mode and sample in SIGMA_ANCHORS
                      and exp not in result.names)
        if shared_exp:
            exp = "sigma_UV_1"
        anchored = f"{sample}_zlo" in result.names
        if not anchored and not (sample == "sigma_UV" and par.sigma_duty):
            zp = par.pivot_of(sample)
            ax.axvline(zp, color="0.4", ls=":", lw=1,
                       label=f"pivot $z_p={zp:g}$")
        if anchored:   # exponent derived from the two anchor values
            lo = result.samples[:, result.names.index(f"{sample}_zlo")]
            if model_of[sample][1]:   # log10 M: exponent of M itself
                hi = result.samples[:, result.names.index(f"{sample}_zhi")]
                expo = ((hi - lo)
                        / np.log10((1 + par.z_hi) / (1 + par.z_lo)))
            else:
                ratio = (result.samples[:, result.names.index(
                             f"{sample}_ratio")]
                         if f"{sample}_ratio" in result.names else
                         result.samples[:, result.names.index(
                             f"{sample}_zhi")] / lo)
                with np.errstate(divide="ignore", invalid="ignore"):
                    expo = (np.log(ratio)
                            / np.log((1 + par.z_hi) / (1 + par.z_lo)))
            q16, q50, q84 = np.nanpercentile(expo, [16, 50, 84])
            txt = (rf"exponent $= {q50:.2f}^{{+{q84 - q50:.2f}}}"
                   rf"_{{-{q50 - q16:.2f}}}$" "\n(from its values at "
                   rf"$z = {par.z_lo:g}, {par.z_hi:g}$)")
        elif sample == "logMc" and par.knee_vcirc:   # derived exponent
            thin = result.samples[::max(1, len(result.samples) // 2000)]
            named = [result.parameter_set.to_dict(s) for s in thin]
            # one value if a is constant in z, else at both ends
            ends = (sorted({min(zs), max(zs)}) if "a_1" not in named[0]
                    or named[0]["a_1"] != 0 else [par.pivot_of(sample)])
            txt = r"exponent $= \epsilon_0\,{\rm exp.}/a - 3/2$"
            for z in ends:
                q16, q50, q84 = np.percentile(
                    [par.knee_exponent(d, z) for d in named], [16, 50, 84])
                txt += ("\n" + rf"$= {q50:.2f}^{{+{q84 - q50:.2f}}}"
                        rf"_{{-{q50 - q16:.2f}}}$"
                        + (f" at $z = {z:g}$" if len(ends) > 1 else ""))
        elif sample == "sigma_UV" and par.sigma_duty:
            txt = (r"at $10^{10.5}M_\odot$: $[\sigma_{{\rm UV},0}^2 + "
                   r"\Delta M_{\rm UV}^2\,p(1-p)]^{1/2}$")
            for n, sym in (("sigma_UV_0", r"\sigma_{{\rm UV},0}"),
                           (SIGMA_DUTY, r"f_{\rm duty}")):
                if n not in result.names:   # --f-duty / --sigma-uv0 VALUE
                    v = duty_fixed(result.parameter_set)[n]
                    txt += "\n" rf"${sym} = {v:g}$ (fixed)"
                    continue
                q16, q50, q84 = np.percentile(
                    result.samples[:, result.names.index(n)], [16, 50, 84])
                txt += ("\n" rf"${sym} = {q50:.2f}^{{+{q84 - q50:.2f}}}"
                        rf"_{{-{q50 - q16:.2f}}}$")
        elif sample == "sigma_UV" and SIGMA_Z_SLOPE in result.names:
            q16, q50, q84 = np.percentile(
                result.samples[:, result.names.index(SIGMA_Z_SLOPE)],
                [16, 50, 84])
            txt = (r"at $10^{10.5}M_\odot$, linear in $\log_{10}(1+z)$:"
                   "\n" rf"slope $= {q50:.2f}^{{+{q84 - q50:.2f}}}"
                   rf"_{{-{q50 - q16:.2f}}}$ mag/dex")
        elif sample == "sigma_UV" and par.sigma_vcirc:
            q16, q50, q84 = np.percentile(
                result.samples[:, result.names.index(SIGMA_VC_SLOPE)],
                [16, 50, 84])
            txt = (r"at $10^{10.5}M_\odot$; $\sigma_{\rm UV} = "
                   r"\sigma_{{\rm UV},0} + s\,\log_{10}(v_{\rm c}/v_0)$"
                   "\n" rf"$s = {q50:.2f}^{{+{q84 - q50:.2f}}}"
                   rf"_{{-{q50 - q16:.2f}}}$ mag/dex")
        elif f"{sample}_d1pz" in result.names:
            j = result.names.index(f"{sample}_d1pz")
            q16, q50, q84 = np.percentile(result.samples[:, j], [16, 50, 84])
            txt = (rf"slope $= {q50:.3f}^{{+{q84 - q50:.3f}}}"
                   rf"_{{-{q50 - q16:.3f}}}$" "\n(linear in "
                   rf"$(1+z)/(1+z_p)$)")
        elif exp in result.names:
            j = result.names.index(exp)
            q16, q50, q84 = np.percentile(result.samples[:, j], [16, 50, 84])
            txt = (rf"exponent $= {q50:.2f}^{{+{q84 - q50:.2f}}}"
                   rf"_{{-{q50 - q16:.2f}}}$"
                   + ("\n(shared by all of $\\sigma_{\\rm UV}(M_{\\rm h})$)"
                      if shared_exp else ""))
        else:
            txt = "constant in z"
        ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha="right",
                va="top", fontsize=10,
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
        ax.set_ylabel(LABELS[sample])
        if sample in LOG10_DISPLAY:   # eps0: log axis, as in the corner
            ax.set_yscale("log")
        ax.set_xlabel("$z$")
        ax.set_xlim(z_grid[0], z_grid[-1])
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="lower left", fontsize=8)
    title = ("EPOCHS-v2 UVLF joint fit, $z = "
             + ", ".join(f"{z:g}" for z in zs) + "$: "
             r"$A(z) = A(z_p)\,[(1+z)/(1+z_p)]^{\rm exponent}$")
    if gof is not None:
        title += ("\n" + rf"$\chi^2/{{\rm dof}} = {gof['chi2']:.1f}/{gof['dof']}"
                  rf" = {gof['chi2_red']:.2f}$, $p = {gof['p_value']:.2g}$"
                  " (all bins, posterior median)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def redshift_colours(zs):
    """One colour per redshift bin, ordered dark (lowest z) to light:
    ``cividis`` over [0, 0.75]. For the six EPOCHS-v2 bins adjacent colours
    differ by OKLab dE >= 10 and the lightest keeps 2:1 contrast on white;
    cividis is built for colour-vision deficiency, and its monotonic
    lightness reads as an order."""
    cmap = matplotlib.colormaps["cividis"]
    return [cmap(x) for x in np.linspace(0.0, 0.75, len(zs))]


def plot_combined_z(result, like, zs, datasets, data_all, lit, muv_max,
                    path, n_draws=200, seed=0, grid_step=0.1):
    """Every redshift bin of a joint fit overlaid, coloured by z.

    Four panels: (a) the UVLF with the data (EPOCHS-v2 filled where fitted,
    open where not; literature sets with their own markers); (b) SFE(Mh);
    (c) mean M_UV(Mh); (d) the galaxy bias in M_UV bins of the EPOCHS-v2
    width. Each shows the posterior median and 16-84% band per bin, from the
    same draws as the single-bin plots. ``lit`` is ``{z: [(Dataset, data
    dict), ...]}``. A bin of literature data only (``--bouwens21`` etc.) has
    ``None`` in ``datasets`` and no entry in ``data_all``.
    """
    par = like.parametrization
    draws = posterior_draws(result, n_draws, seed)
    median = result.median_params()
    colours = redshift_colours(zs)
    lit_points = [d for z in zs for _, d in lit.get(z, [])]
    bright = min([-23.5] + [float(np.min(d["MUV"] - d["dMUV"] / 2)) - 0.2
                            for d in lit_points])
    muv_grid = np.arange(np.floor(bright * 2) / 2, -16.5 + grid_step / 2,
                         grid_step)

    def band(curves):
        return np.nanpercentile(np.asarray(curves, float), [16, 84], axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_lf, ax_sfe, ax_muv, ax_b = axes.flat
    phi_ranges, muv_ranges, sfe_ranges = [], [], []
    for z, colour, dataset in zip(zs, colours, datasets):
        print(f"  combined plot: z = {z:g}", flush=True)
        obs = plot_observables(like, z)
        if z in ZBIN_EDGES:
            zlo, zhi = ZBIN_EDGES[z]
            label = rf"$z = {z:g}$ (${zlo:g}$-${zhi:g}$)"
        else:
            label = rf"$z \sim {z:g}$"

        # (a) UVLF
        lo, hi = band([model_uvlf(obs, par, d, z, muv_grid) for d in draws])
        ax_lf.fill_between(muv_grid, lo, hi, color=colour, alpha=0.15, lw=0)
        ax_lf.plot(muv_grid, model_uvlf(obs, par, median, z, muv_grid),
                   color=colour, lw=2, label=label)
        d_all = data_all.get(z)
        if d_all is not None:
            fit = (d_all["MUV"] <= muv_max if muv_max is not None
                   else np.ones(len(d_all["MUV"]), bool))
            for sel, mfc in ((fit, colour), (~fit, "white")):
                if sel.any():
                    ax_lf.errorbar(d_all["MUV"][sel], d_all["phi"][sel],
                                   yerr=[d_all["phi_err_low"][sel],
                                         d_all["phi_err_upp"][sel]],
                                   fmt="o", color=colour, mfc=mfc, ms=6,
                                   mec=colour, capsize=0, lw=1, zorder=5)
            phi_ranges.append(d_all["phi"])
        for ds, d in lit.get(z, []):
            style = LIT_STYLES.get(d["name"], dict(fmt="s"))
            ax_lf.errorbar(d["MUV"], d["phi"],
                           yerr=[d["phi_err_low"], d["phi_err_upp"]],
                           fmt=style["fmt"], color=colour, mfc=colour,
                           mec="k", ms=7, capsize=0, lw=1, zorder=6)
            phi_ranges.append(d["phi"])

        # (b) SFE and (c) M_UV against halo mass
        sfe = halo_relation(result, like, median, z,
                            lambda m, Mh: m.star_formation_efficiency(Mh),
                            n_draws, seed)
        muv = halo_relation(result, like, median, z,
                            lambda m, Mh: m.MUV(Mh), n_draws, seed)
        for ax, rel in ((ax_sfe, sfe), (ax_muv, muv)):
            ax.fill_between(LOG10_MH_GRID, rel["lo"], rel["hi"],
                            color=colour, alpha=0.15, lw=0)
            ax.plot(LOG10_MH_GRID, rel["median"], color=colour, lw=2)
        sfe_ranges.append(sfe["median"])
        muv_ranges.append(fitted_muv_range(
            ([dataset] if dataset is not None else [])
            + [ds for ds, _ in lit.get(z, [])]))

        # (d) galaxy bias in M_UV bins
        def binned(named):
            b = obs.galaxy_bias(muv_grid, BIN_WIDTH,
                                **par.params_for_redshift(named, z))
            return np.where(b > 0, b, np.nan)   # 0 = no galaxies in the bin
        lo, hi = band([binned(d) for d in draws])
        ax_b.fill_between(muv_grid, lo, hi, color=colour, alpha=0.15, lw=0)
        ax_b.plot(muv_grid, binned(median), color=colour, lw=2)

    # (a) axes, z legend and a marker key for the data
    phi_all = np.concatenate(phi_ranges)
    ax_lf.set_yscale("log")
    ax_lf.set_ylim(0.2 * phi_all.min(), 5 * phi_all.max())
    ax_lf.set_xlim(muv_grid[0], muv_grid[-1])
    ax_lf.set_xlabel(r"$M_{\rm UV}$")
    ax_lf.set_ylabel(r"$\Phi\ [{\rm Mpc^{-3}\,mag^{-1}}]$")
    ax_lf.set_title("(a) UV luminosity function", fontsize=11, loc="left")
    z_legend = ax_lf.legend(loc="lower right", fontsize=9, title="bin",
                            title_fontsize=9)
    ax_lf.add_artist(z_legend)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], ls="none", marker="o", color="0.3", ms=6,
                  label="EPOCHS-v2 (fitted)"),
           Line2D([], [], ls="none", marker="o", color="0.3", mfc="white",
                  ms=6, label="EPOCHS-v2 (not fitted)")]
    for name in dict.fromkeys(d["name"] for d in lit_points):
        key.append(Line2D([], [], ls="none", color="0.3", mec="k", ms=7,
                          marker=LIT_STYLES.get(name, dict(fmt="s"))["fmt"],
                          label=name))
    ax_lf.legend(handles=key, loc="upper left", fontsize=9)
    if muv_max is not None:
        ax_lf.axvline(muv_max + BIN_WIDTH / 2, color="0.4", ls=":", lw=1)

    # (b) SFE
    sfe_all = np.concatenate(sfe_ranges)
    ax_sfe.set_yscale("log")
    ax_sfe.set_ylim(max(1e-4, 0.5 * sfe_all.min()), 3 * sfe_all.max())
    ax_sfe.set_xlim(LOG10_MH_GRID[0], LOG10_MH_GRID[-1])
    ax_sfe.set_xlabel(r"$\log_{10}(M_{\rm h}/M_\odot)$")
    ax_sfe.set_ylabel(r"$\epsilon(M_{\rm h}) = {\rm SFR}\,/\,"
                      r"(f_{\rm b}\,\dot M_{\rm h})$")
    ax_sfe.set_title("(b) star-formation efficiency", fontsize=11,
                     loc="left")

    # (c) M_UV - Mh: y range covers every bin's fitted magnitudes
    bright_fit = min(r[0] for r in muv_ranges)
    faint_fit = max(r[1] for r in muv_ranges)
    ax_muv.set_ylim(faint_fit + 4, bright_fit - 1)   # brighter up
    ax_muv.set_xlim(LOG10_MH_GRID[0], LOG10_MH_GRID[-1])
    ax_muv.set_xlabel(r"$\log_{10}(M_{\rm h}/M_\odot)$")
    ax_muv.set_ylabel(r"$\langle M_{\rm UV}\rangle(M_{\rm h})$ "
                      "(dust attenuated)")
    ax_muv.set_title(r"(c) mean $M_{\rm UV}$ of centrals", fontsize=11,
                     loc="left")

    # (d) bias
    ax_b.set_xlim(muv_grid[0], muv_grid[-1])
    ax_b.set_xlabel(r"$M_{\rm UV}$ (bin of width "
                    rf"$\Delta M_{{\rm UV}}={BIN_WIDTH:g}$)")
    ax_b.set_ylabel(r"galaxy bias $b_{\rm g}$")
    ax_b.set_title(r"(d) galaxy bias $b_{\rm g}(M_{\rm UV})$", fontsize=11,
                   loc="left")
    if muv_max is not None:
        ax_b.axvline(muv_max + BIN_WIDTH / 2, color="0.4", ls=":", lw=1)
    for ax in axes.flat:
        ax.grid(color="0.93", lw=0.6)

    fig.suptitle("EPOCHS-v2 UVLF joint fit" + literature_line(
        [(None, d) for d in lit_points]).replace("\n", " ")
        + ": posterior median and 16-84% per redshift bin", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def joint_plot_paths(outdir, zs, like):
    return ([outdir / f"{k}.pdf" for k in ("corner", "params_vs_z",
                                           "combined_z", "convergence")]
            + [outdir / z_folder(z) / f"{k}.pdf"
               for z in zs for k in joint_plot_kinds(like)])


def joint_plot_kinds(like):
    """Per-bin plot names of a joint fit (with the dust plots if any)."""
    return JOINT_PLOT_KINDS + (DUST_PLOT_KINDS if fit_has_dust(like) else ())


def make_joint_plots(result, burnin, chain_source, ctx):
    """Corner, parameters-vs-z and convergence plots in the run folder, and
    the single-z plots (UVLF + residuals, SFE, M_UV-Mh, A_UV-Mh, bias) of each bin
    in its ``z=<z>`` subfolder. Returns the convergence summary."""
    a, like, zs = ctx["args"], ctx["like"], ctx["zs"]
    ref, spec, source = ctx["ref"], ctx["spec"], a.shuntov
    truths = shuntov_powerlaw(source, zs, a.z_pivot)
    for n, zn in joint_pivots(result.parameter_set).items():
        truths[f"{n}_0"] = shuntov25_values(zn, source)[n]
    truths[SIGMA_VC_SLOPE] = 3 * truths[f"{SIGMA_SLOPE}_0"]
    if sigma_duty(result.parameter_set):   # not their total scatter
        del truths["sigma_UV_0"]
    plot_corner(
        result, truths, a.outdir / "corner.pdf",
        header=("EPOCHS-v2 UVLF, joint fit\n$z = "
                + ", ".join(f"{z:g}" for z in zs) + "$"
                + literature_line([x for z in zs for x in ctx["lit"][z]])
                + "\n" + (rf"linear in $z$ about $z_p = {a.z_pivot:g}$"
                          if getattr(a, "evolution", "powerlaw") == "linear"
                          else rf"power law in $(1+z)/(1+z_p)$, "
                               rf"$z_p = {a.z_pivot:g}$")
                + "".join(
                    f"\n{n}: values at $z = {min(zs):g}, {max(zs):g}$"
                    for n in anchored_names(result.parameter_set))
                + "".join(
                    f"\n{n}: value at $z = {min(zs):g}$, ratio "
                    rf"$z = {max(zs):g}$ / ${min(zs):g}$ in (0, 1]"
                    for n in ratio_names(result.parameter_set))
                + ("" if mc_fixed_value(result.parameter_set) is None else
                   "\n" rf"$\log_{{10}}(M_c/M_\odot) = "
                   rf"{mc_fixed_value(result.parameter_set):g}$ at "
                   rf"$z = {MC_FIXED_Z:g}$ (fixed),"
                   + ("\nconstant in z" if "logMc" in a.no_evolve
                      else "\n" r"exponent $= \epsilon_0\,{\rm exp.}/a - 3/2$"
                      if mc_vcirc(result.parameter_set)
                      else "\nits exponent from there"))
                + ("\n" + rf"{LABELS['sigma_UV_0']}: at $z = {SIGMA_VCIRC_Z:g}$;"
                   "\n" r"$\sigma_{\rm UV}$ linear in $\log_{10}v_{\rm c}$"
                   if sigma_vcirc(result.parameter_set) else "")
                + ("\n" + rf"{LABELS['sigma_UV_0']}: at $z = {SIGMA_VCIRC_Z:g}$;"
                   "\n" r"$\sigma_{\rm UV}$ linear in $\log_{10}(1+z)$"
                   if sigma_log1pz(result.parameter_set) else "")
                + ("\n" + rf"{LABELS['sigma_UV_0']}: $\sigma_{{{{\rm UV}},0}}$,"
                   " constant in $z$" if sigma_duty(result.parameter_set)
                   and "sigma_UV_0" in result.names else "")
                + f"\nred: {ref} (power-law\napproximation over these z)"),
        fixed_txt="\n".join(joint_fixed_lines(spec, source, ref,
                                              a.no_evolve)))
    gof = goodness_of_fit(like.chi2(result.median_params()), like.ndata,
                          len(result.names))
    plot_params_vs_z(result, like, zs, source, ref,
                     a.outdir / "params_vs_z.pdf", n_draws=a.plot_draws,
                     seed=a.seed, gof=gof)
    plot_combined_z(result, like, zs, ctx["datasets"], ctx["data_all"],
                    ctx["lit"], a.muv_max, a.outdir / "combined_z.pdf",
                    n_draws=a.plot_draws, seed=a.seed)
    common = dict(n_draws=a.plot_draws, seed=a.seed, spec=spec, ref=ref)
    for z, dataset in zip(zs, ctx["datasets"]):
        print(f"  plots of z = {z:g}", flush=True)
        zdir = a.outdir / z_folder(z)
        zdir.mkdir(exist_ok=True)
        refz = joint_reference(z, source)
        lit = ctx["lit"][z]
        fitted = ([dataset] if dataset is not None else []) + [
            ds for ds, _ in lit]
        plot_uvlf_residuals(result, like, dataset, ctx["data_all"].get(z), refz,
                            z, a.muv_max, zdir / "uvlf_residuals.pdf",
                            n_free=0, lit=lit, **common)
        plot_sfe_mhalo(result, like, fitted, refz, z,
                       zdir / "sfe_mhalo.pdf", **common)
        plot_muv_mhalo(result, like, fitted, refz, z,
                       zdir / "muv_mhalo.pdf", **common)
        if fit_has_dust(like):
            plot_auv_mhalo(result, like, fitted, refz, z,
                           zdir / "auv_mhalo.pdf", **common)
        plot_galaxy_bias(result, like, dataset, refz, z, a.muv_max,
                         zdir / "galaxy_bias.pdf", **common)
    if chain_source is None:   # dynesty: no chain (see run_nested)
        return None
    return plot_convergence(chain_source, result.names, burnin,
                            a.outdir / "convergence.pdf",
                            check_every=a.check_every)


def d1pz_prior(args):
    """Prior of the slopes A_d1pz of ``--evolution linear``: ``--d1pz-prior LO
    HI``, or :data:`D1PZ_PRIOR`."""
    lims = getattr(args, "d1pz_prior", None)
    return D1PZ_PRIOR if lims is None else Uniform(*lims)


def exponent_prior(args):
    """Prior of the power-law exponents: ``--exponent-prior LO HI``, or
    :data:`EXPONENT_PRIOR`."""
    lims = getattr(args, "exponent_prior", None)
    return EXPONENT_PRIOR if lims is None else Uniform(*lims)


#: Literature sets with an option of their own for joint fits (never
#: defaults): option name -> set. They may add bins without EPOCHS-v2 data.
EXTRA_LIT = {
    "bouwens21": "Bouwens+21",
    "bowler15": "Bowler+15",
    "stefanon19": "Stefanon+19",
    "bowler20": "Bowler+20",
}
#: --z-pivot without any EXTRA_LIT option (with one: the lowest fitted z)
Z_PIVOT_DEFAULT = 7.0
#: largest |z_lit - z_bin| for a literature redshift to belong to a bin (as in
#: literature_data.load_literature_uvlf)
LIT_DZ_MAX = 0.5


def literature_only_bins(extra, epochs_zs):
    """Joint-fit bins of literature data only: the redshifts of ``extra``
    (``{set name: [z, ...]}``, as ``args.extra_lit``) with no EPOCHS-v2 bin
    of ``epochs_zs``, nor an earlier such bin, within LIT_DZ_MAX. Sets come
    in ``extra`` order, so Bowler+15's z = 5.9 joins Bouwens+21's z = 6."""
    bins = []
    for zs in extra.values():
        for z in sorted(zs):
            if not any(abs(z - zb) <= LIT_DZ_MAX
                       for zb in [*epochs_zs, *bins]):
                bins.append(z)
    return sorted(bins)


def extra_lit_tags(extra):
    """Folder tags of the sets of ``extra`` fitted at only some of their
    redshifts: ``{"Bouwens+21": "z2-6"}`` for a run of consecutive tabulated
    redshifts, else e.g. ``"z2+4+6"``. Sets at all their redshifts get none,
    so their folders keep the plain name."""
    tags = {}
    for name, zs in extra.items():
        tab = literature_redshifts(name)
        if len(zs) == len(tab):
            continue
        i = [tab.index(z) for z in zs]
        tags[name] = ("z" + (f"{zs[0]:g}-{zs[-1]:g}" if len(zs) > 2 and
                             i == list(range(i[0], i[-1] + 1))
                             else "+".join(f"{z:g}" for z in zs)))
    return tags


def extra_lit_at(extra, z):
    """The sets of ``extra`` (``{set name: [z, ...]}``) with a selected
    redshift within LIT_DZ_MAX of bin z."""
    return [name for name, zs in extra.items()
            if any(abs(z - zx) <= LIT_DZ_MAX for zx in zs)]


def run_joint(args):
    """Fit all ``args.redshifts`` bins at once with power-law evolution.

    Same sampling, checkpointing, resuming and outputs as
    :func:`run_redshift`, in ``output_root()/joint_powerlaw/
    fixed=..._shuntov25_<src>
    [_const=..]/z=<z1>+<z2>+...[_n]/``.
    """
    zs = args.redshifts
    spec = fixed_spec(args.fix, args.free, args.satellites, args.sigma_mh,
                      args.sigma_prior, args.sigma_min, args.tvir_min)
    spec.sigma_evolution = args.sigma_evolution
    spec.f_duty, spec.sigma_uv0 = args.f_duty, args.sigma_uv0
    evolving = [n for n in fit_names(spec) if n not in spec and n in PRIORS]
    if spec.sigma_mh == "anchors":   # one exponent for the whole sigma_UV
        evolving = [n for n in evolving if n not in SIGMA_ANCHORS] + (
            ["sigma_UV"] if any(n not in spec for n in SIGMA_ANCHORS) else [])
    bad = [n for n in args.no_evolve if n not in evolving]
    if bad:
        raise SystemExit(f"--no-evolve {', '.join(bad)}: only free "
                         "parameters can be held constant in z"
                         + (" (with --sigma-mh anchors the anchors share "
                            "one exponent: --no-evolve sigma_UV)"
                            if set(bad) & set(SIGMA_ANCHORS) else ""))
    ref = shuntov_label(args.shuntov)
    # --bouwens21 etc.: their redshifts with no EPOCHS-v2 bin nearby are
    # bins of their own, fitted to literature data only
    extra = args.extra_lit
    lit_only = literature_only_bins(extra, zs)
    zs = sorted(set(zs) | set(lit_only))
    print_mh_min(args, zs)
    print(f"Joint fit of z = {', '.join(f'{z:g}' for z in zs)}"
          + (f" (z = {', '.join(f'{z:g}' for z in lit_only)}: "
             "literature only)" if lit_only else "")
          + (": eps0, Mc and sigma_UV evolve linearly in 1+z, A(z) = A(z_p) "
             "+ A_d1pz [(1+z)/(1+z_p) - 1] (log10 for eps0 and Mc), a and b "
             "anchored, "
             if args.evolution == "linear" else
             ": free parameters evolve as A(z) = A(z_p) [(1+z)/(1+z_p)]^A_1, ")
          + f"z_p = {args.z_pivot:g}")

    # datasets: one per bin, None for the literature-only bins; data_all
    # and fitted: the EPOCHS-v2 bins only
    datasets, data_all, fitted = [], {}, []
    for z in zs:
        if z in lit_only:
            datasets.append(None)
            continue
        data_all[z] = load_austin26_uvlf(z)
        d = load_austin26_uvlf(z, muv_max=args.muv_max)
        fitted.append(d)
        datasets.append(Dataset.uvlf(
            z=z, MUV=d["MUV"], phi=d["phi"], sigma_low=d["phi_err_low"],
            sigma_upp=d["phi_err_upp"], dMUV=d["dMUV"],
            label=f"EPOCHS-v2 UVLF z={z:g}"))
        print(f"  z = {z:g}: fitting {datasets[-1].data.size} of "
              f"{len(data_all[z]['MUV'])} bins (M_UV <= {args.muv_max})")
    lit = {}
    for z in zs:
        here = extra_lit_at(extra, z)
        if z in lit_only:
            print(f"  z = {z:g}: {', '.join(here)} only (no EPOCHS-v2 bin)")
        lit[z] = literature_sets(args.lit, z, args.muv_max, extra=here,
                                 epochs=z not in lit_only)
    empty = [z for z in lit_only if not lit[z]]
    if empty:
        raise SystemExit("no literature point at z = "
                         f"{', '.join(f'{z:g}' for z in empty)} passes "
                         f"M_UV <= {args.muv_max}; leave those z out")
    epochs_zs = [z for z in zs if z not in lit_only]
    epochs_datasets = [d for d in datasets if d is not None]
    lit_all = [item for z in zs for item in lit[z]]

    params, roles = build_joint_parameters(
        spec, args.shuntov, zs, args.z_pivot, args.no_evolve,
        exponent_prior=exponent_prior(args), priors=param_priors(args),
        slope_evolution=args.slope_evolution,
        mc_evolution=args.mc_evolution,
        sigma_evolution=args.sigma_evolution,
        a_evolution=args.a_evolution, mc_fixed=args.mc_fixed,
        evolution=args.evolution, d1pz_prior=d1pz_prior(args),
        f_duty=args.f_duty, sigma_uv0=args.sigma_uv0)
    anchored, ratios = anchored_names(params), ratio_names(params)
    if args.evolution == "linear":
        print(f"Slope prior A_d1pz (each parameter linear in 1+z): "
              f"{d1pz_prior(args)!r}")
    print("Exponent prior (each power-law parameter"
          + (f" but {', '.join(anchored + ratios)}" if anchored + ratios
             else "") + "): " f"{exponent_prior(args)!r}")
    for n in anchored:
        print(f"{n}: power law through its values at z = {min(zs):g} and "
              f"{max(zs):g}, each with the single-z prior of {n}")
    for n in ratios:
        print(f"{n}: power law through {n}(z = {min(zs):g}), with the "
              f"single-z prior of {n}, and {n}(z = {max(zs):g}) = {n}_ratio "
              f"x {n}(z = {min(zs):g}), {n}_ratio ~ {RATIO_PRIOR!r}")
    if mc_fixed_value(params) is not None:
        print(f"logMc: log10 Mc = {mc_fixed_value(params):g} "
              + ("at every z (fixed; --no-evolve logMc)"
                 if "logMc" in args.no_evolve else
                 f"at z = {MC_FIXED_Z:g} (fixed), Mc ~ "
                 f"[(1+z)/{1 + MC_FIXED_Z:g}]^gamma, gamma = eps0_1 / a(z) "
                 "- 3/2 (derived; --Mc-evolution vcirc)"
                 + (" = -3/2, as eps0 is constant in z"
                    if "eps0" in args.no_evolve else "")
                 if mc_vcirc(params) else
                 f"at z = {MC_FIXED_Z:g} (fixed), Mc ~ "
                 f"[(1+z)/{1 + MC_FIXED_Z:g}]^logMc_1"))
    print("Free: " + ", ".join(params.names))
    record = joint_params_record(params, roles, zs, args.z_pivot,
                                 args.shuntov)
    settings = sampler_settings(args, {
        **joint_run_settings(args, params, epochs_datasets, zs),
        **literature_settings(lit_all)})
    data_rec = {k: np.concatenate([np.asarray(d[k], float) for d in fitted])
                for k in DATA_ARRAYS}
    data_rec["z"] = np.concatenate([np.full(len(d["MUV"]), z)
                                    for z, d in zip(epochs_zs, fitted)])
    data_rec.update(dMUV=float(BIN_WIDTH), source=DATA_FILE.name,
                    muv_max=(np.nan if args.muv_max is None
                             else float(args.muv_max)))
    if args.outdir is None:
        label = fixed_label(spec, args.shuntov, args.dust) + (
            f"_const={'+'.join(args.no_evolve)}" if args.no_evolve else "") + (
            anchor_label(params, args.evolution))
        root = sampler_root(output_root(list(dict.fromkeys(
            d["name"] for _, d in lit_all)), extra_lit_tags(extra)), args)
        fixed_dir = root / JOINT_DIR / label
        base = "z=" + "+".join(f"{z:g}" for z in zs)
        print(f"Choosing the output folder in {fixed_dir}:")
        args.outdir, how = choose_run_dir(fixed_dir, base, settings,
                                          data_rec, sampler=args.sampler)
        print(f"  using {args.outdir.name} ({how})")
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {args.outdir}")
    params_path = args.outdir / "params.h5"
    stored = read_data(params_path)
    if stored is not None and not data_matches(stored, data_rec):
        raise SystemExit(f"{params_path} holds different fitted data from "
                         "this run; use another --outdir.")
    write_params(params_path, record,
                 nwalkers=(args.nwalkers if args.sampler == "emcee"
                           else None))
    write_data(params_path, data_rec)
    write_literature(params_path, lit_all)

    like = GaussianLikelihood(
        epochs_datasets + [ds for ds, _ in lit_all],
        ModelParametrization("powerlaw", params, z_pivot=args.z_pivot,
                             z_lo=min(zs), z_hi=max(zs),
                             sigma_anchors=spec.sigma_mh == "anchors",
                             pivots=joint_pivots(params),
                             knee_vcirc=mc_vcirc(params),
                             sigma_vcirc=sigma_vcirc(params),
                             sigma_duty=sigma_duty(params)),
        hmf_points=args.hmf_points,
        model_kwargs=model_kwargs(args))
    ctx = dict(args=args, like=like, zs=zs, ref=ref, spec=spec,
               datasets=datasets, data_all=data_all, lit=lit)
    return run_chain(
        args, params, like, settings, ref, joint_reference(zs[0],
                                                           args.shuntov),
        plot_paths=joint_plot_paths(args.outdir, zs, like),
        plot_fn=lambda result, burnin, ck: make_joint_plots(
            result, burnin, ck, ctx))


MOVES_HELP = {
    "de": "differential evolution: 80% DEMove + 20% DESnookerMove",
    "stretch": "emcee's default stretch move",
}


def make_moves(name):
    """emcee proposal for ``--moves``.

    ``"de"``: emcee's recommended mix of differential-evolution moves, which
    adapt to correlated, elongated posteriors (such as the eps0 - Mc - a
    degeneracy of a UVLF fit) much better than the stretch move.
    ``"stretch"``: emcee's default affine-invariant stretch move.
    The proposal changes only how efficiently the posterior is explored, not
    the posterior itself, so it may differ between sessions of one chain.
    """
    import emcee

    if name == "de":
        return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    if name == "stretch":
        return emcee.moves.StretchMove()
    raise ValueError(f"unknown moves {name!r}")


def mark_converged(path, n):
    import h5py
    with h5py.File(path, "a") as f:
        f.attrs[CONVERGED_ATTR] = int(n)


def _sigterm_to_keyboardinterrupt():
    """Make ``kill <pid>`` (SIGTERM, also sent by SLURM at walltime) and a
    closed terminal (SIGHUP, unless ignored as under ``nohup``) behave like
    Ctrl-C in this process, so the fit and plots are still written.

    Pool workers forked later inherit the handler; there it restores the
    default and re-raises, so ``Pool.terminate()`` still kills them.
    """
    import os
    import signal

    main_pid = os.getpid()

    def handler(signum, frame):
        if os.getpid() != main_pid:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, handler)
    # A closed terminal / dropped remote session (SIGHUP) likewise, unless
    # it is ignored (started under nohup), so nohup runs survive logout.
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, handler)


def parse_muv_max(text):
    return None if text.lower() == "none" else float(text)


def parse_redshifts(values):
    """``--z`` values -> sorted unique EPOCHS-v2 bin centres ("all" = every
    bin)."""
    zs = []
    for v in values:
        if v.lower() == "all":
            zs.extend(REDSHIFTS)
            continue
        try:
            z = float(v)
        except ValueError:
            raise SystemExit(f"--z {v!r}: expected a redshift or 'all'")
        if not any(np.isclose(z, zz) for zz in REDSHIFTS):
            raise SystemExit(f"--z {v}: not an EPOCHS-v2 bin; choose from "
                             f"{REDSHIFTS} or 'all'")
        zs.append(z)
    return sorted(set(zs))


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--z", nargs="+", default=["7"], metavar="Z",
                    help="EPOCHS-v2 redshift-bin centre(s), fitted one after "
                         f"another: any of {', '.join(f'{z:g}' for z in REDSHIFTS)}"
                         ", or 'all' (default 7)")
    ap.add_argument("--muv-max", type=parse_muv_max, default=-18.0,
                    help="fit only bins with M_UV <= this; 'none' fits all "
                         "(default -18, the EPOCHS-v2 fiducial cut)")
    ap.add_argument("--nwalkers", type=int, default=32)
    ap.add_argument("--nsteps", type=int, default=100000,
                    help="cap on the TOTAL steps per walker, including any "
                         "already in a resumed checkpoint (with "
                         "--no-converge: the total length)")
    ap.add_argument("--no-converge", action="store_true",
                    help="run exactly --nsteps instead of stopping on the "
                         "autocorrelation criterion")
    ap.add_argument("--check-every", type=int, default=50,
                    help="steps between convergence checks")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--init", choices=("prior", "fiducial"), default="prior",
                    help="walker start for a NEW chain: 'prior' (default) "
                         "draws each walker from the priors; 'fiducial' is a "
                         "Gaussian ball around the Shuntov+25 values (width "
                         "--init-scatter). Ignored when resuming.")
    ap.add_argument("--init-scatter", type=float, default=1e-3,
                    help="fractional Gaussian width of the 'fiducial' start "
                         "(default 1e-3)")
    ap.add_argument("--moves", choices=tuple(MOVES_HELP), default="de",
                    help="emcee proposal: 'de' (default; "
                         f"{MOVES_HELP['de'].replace('%', '%%')}) or 'stretch' "
                         f"({MOVES_HELP['stretch'].replace('%', '%%')}). May be changed on a "
                         "resume.")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for the walker start (new chains only)")
    ap.add_argument("--hmf-points", type=int, default=256,
                    help="HMF mass-grid points for the UVLF integral")
    ap.add_argument("--satellites", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="include satellites (satellite HOD logMcut, logMsat, "
                         "asat fixed at Shuntov+25 unless --free'd); by "
                         "default the model is centrals only "
                         "(--no-satellites)")
    ap.add_argument("--sigma-mh", nargs="?", const="slope", default=None,
                    choices=SIGMA_MH_CHOICES,
                    help="mass-dependent scatter, linear in log10 Mh and "
                         "smoothed to tend to the floor --sigma-min "
                         "instead of crossing it. "
                         "'slope' (the default with no value): sigma_UV at "
                         "10^10.5 Msun and the slope dsigma_UV_dlogMh "
                         "(mag/dex). 'anchors': sigma_UV_Mlo and "
                         "sigma_UV_Mhi, sigma_UV at 10^9.5 and 10^11.5 Msun "
                         "(each with the sigma_UV prior), joined by a "
                         "straight line. With --joint the parameters evolve "
                         "with z. Default: constant sigma_UV")
    ap.add_argument("--dust", choices=(*DUST_CHOICES, *DUST_ALIASES),
                    default="b14epochs",
                    help="dust prescription: 'b14epochs' (Bouwens+14 at "
                         "z < 7; at z >= 7 the Bouwens+14 z = 7 slope, -0.20, "
                         "through the Paper-1 beta(M_UV=-19, z) and "
                         "sigma_beta(z); with Meurer+99; also accepted as "
                         "'default'), 'b14epochsz8' (the same switching at "
                         "z = 8 with the z = 8 slope: 'b14epochs' before "
                         "2026-12-16), "
                         "'bouwens14' (Bouwens+14 beta-M_UV with Meurer+99; "
                         "the halogal default), 'epochs' (EPOCHS Paper-1 "
                         "beta-M_UV fits with Meurer+99) or 'none' "
                         "(default: %(default)s)")
    for coeff, value, what in (
            ("C0", DUST_C0, "intercept"),
            ("C1", DUST_C1, "slope, > 0,")):
        ap.add_argument(f"--dust-{coeff}", dest=f"dust_{coeff.lower()}",
                        type=float, default=None, metavar=coeff,
                        help=f"{what} of A_UV = max(0, C0 + C1 beta) in the "
                             f"--dust law (default {value:g}, Meurer+99); "
                             "the intrinsic slope is beta = -C0/C1. Other "
                             "values than Meurer+99's add _C0=.._C1=.. to "
                             "the dust name in the folder")
    ap.add_argument("--replot", action="store_true",
                    help="remake the plots of an already converged chain "
                         "(by default they are only made if missing)")
    ap.add_argument("--plot-draws", type=int, default=200,
                    help="posterior draws for the UVLF model band")
    ap.add_argument("--fix", action="append", default=[],
                    metavar="NAME[=VALUE]",
                    help="fix NAME (eps0, logMc, a, b, sigma_UV, logMcut, "
                         "logMsat, asat; with --sigma-mh also "
                         "dsigma_UV_dlogMh, with --sigma-mh anchors "
                         "sigma_UV_Mlo, sigma_UV_Mhi instead of sigma_UV; "
                         "masses in log10): at its Shuntov+25 (for "
                         "dsigma_UV_dlogMh: 0) "
                         "value at z if no VALUE is given, else at VALUE. "
                         f"Default fixed set: {', '.join(FIXED_SHUNTOV)} "
                         "(Shuntov+25). Repeatable")
    ap.add_argument("--shuntov", choices=SHUNTOV_SOURCES, default="evo",
                    help="where the Shuntov+25 values (fixed parameters, "
                         "'fiducial' walker start, plot reference) come "
                         "from: 'evo' (default) = their linear "
                         "redshift evolution at the fitted z; 'z4.3', "
                         "'z5.4', 'z7.3' = that bin's Table 2 posterior "
                         "medians, whatever z is fitted")
    ap.add_argument("--free", action="append", default=[], metavar="NAME",
                    help="fit NAME although it is fixed by default (flat "
                         "prior from PRIORS). Repeatable")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="run folder (with several --z: parent of one "
                         "z=<z> folder each); default: the matching "
                         "examples/outputs/EPOCHS_DR2[+<--lit sets>]_UVLF/"
                         "fixed=<p1>+<p2>..._shuntov25_<shuntov>[_n]/"
                         "z=<z>[_n] (see "
                         "above); "
                         "giving --outdir skips that search")
    ap.add_argument("--sampler", choices=("emcee", "dynesty"),
                    default="emcee",
                    help="'emcee' (default): ensemble MCMC, checkpointed to "
                         "chain.h5; 'dynesty': nested sampling, which also "
                         "gives the Bayesian evidence ln Z. dynesty runs go "
                         "in their own outputs/dynesty/<data>_UVLF/... tree, are "
                         "checkpointed every --checkpoint-every seconds and "
                         "resume from the checkpoint when re-run (after "
                         "Ctrl-C, kill or kill -9). --nwalkers, --nsteps, "
                         "--init, --moves, --check-every and --no-converge "
                         "only apply to emcee")
    ap.add_argument("--nlive", type=int, default=500,
                    help="dynesty: number of live points (default 500); part "
                         "of the run settings")
    ap.add_argument("--dlogz", type=float, default=0.1,
                    help="dynesty: stop when the estimated remaining ln Z "
                         "is below this (default 0.1). A finished run is not "
                         "extended by a smaller value")
    ap.add_argument("--ns-bound", default="multi",
                    choices=("multi", "single", "balls", "cubes", "none"),
                    help="dynesty bounding distribution (default multi: "
                         "multiple ellipsoids); part of the run settings")
    ap.add_argument("--ns-sample", default="auto",
                    choices=("auto", "unif", "rwalk", "slice", "rslice"),
                    help="dynesty sampling method (default auto: chosen by "
                         "dynesty from the dimension); part of the run "
                         "settings")
    ap.add_argument("--ns-slices", type=int, default=None, metavar="N",
                    help="dynesty, with --ns-sample rslice or slice: slice "
                         "steps per new live point (default: dynesty's "
                         "3 + number of free parameters). More slices make "
                         "each new point closer to an independent draw, at a "
                         "cost proportional to N; rerunning with 2-3x the "
                         "default is the usual check that it was enough. "
                         "Part of the run settings")
    ap.add_argument("--checkpoint-every", type=float, default=60.0,
                    help="dynesty: seconds between checkpoints (default 60); "
                         "at most this much work is lost by a hard kill")
    ap.add_argument("--joint", action="store_true",
                    help="fit all --z bins at once, each free parameter A "
                         "evolving as A(z) = A(z_p) [(1+z)/(1+z_p)]^A_1 "
                         "(with one bin: the single-z fit, no evolution)")
    ap.add_argument("--z-pivot", type=float, default=None,
                    help="--joint: pivot redshift z_p where each power law "
                         "is normalised (default 7, the lowest EPOCHS-v2 "
                         "bin; with --bouwens21, --bowler15, --stefanon19 "
                         "or --bowler20 the lowest fitted redshift)")
    ap.add_argument("--exponent-prior", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"),
                    help="--joint: flat prior of every power-law exponent "
                         "(default Uniform(-10, 10)). Part of the run "
                         "settings: runs made with the earlier default need "
                         "--exponent-prior -5 5 to resume")
    ap.add_argument("--evolution", choices=EVOLUTION_CHOICES, default=None,
                    help="--joint: 'powerlaw' (default): power laws in "
                         "(1+z) (eps0, Mc, sigma_UV: the value at z_p and "
                         "an exponent ~ --exponent-prior; a and b as "
                         "--a-evolution and --slope-evolution). 'linear': "
                         "eps0, Mc and sigma_UV linear in 1+z about z_p, "
                         "A(z_p) + A_d1pz [(1+z)/(1+z_p) - 1] (log10 for "
                         "eps0 and Mc; the mass slope of a --sigma-mh "
                         "scatter constant in z), with A_d1pz ~ "
                         "--d1pz-prior (folders _evo=linear). "
                         "'powerlaw' is "
                         "the form of runs before 2026-12-16 (folders "
                         "without _evo=linear)")
    ap.add_argument("--d1pz-prior", dest="d1pz_prior", type=float, nargs=2,
                    default=None, metavar=("LO", "HI"),
                    help="--joint --evolution linear (or --sigma-evolution "
                         "linear): flat prior of every "
                         "slope A_d1pz, the change of A per unit "
                         "(1+z)/(1+z_p) (default Uniform(-10, 10); dex for "
                         "eps0 and Mc, mag for sigma_UV)")
    ap.add_argument("--slope-evolution", choices=SLOPE_EVOLUTION_CHOICES,
                    default=None,
                    help="--joint: how the free high-mass SFE slope b "
                         "evolves (a: see --a-evolution). 'ratio' "
                         "(default): b at the lowest fitted z and "
                         "b(z_hi)/b(z_lo) ~ Uniform(0, 1), so b can only "
                         "fall with z; 'anchored': b at the lowest and "
                         "highest fitted z, no direction imposed (both "
                         "keep b physical at every z between); 'linear' "
                         "(--evolution linear only): b(z_p) + b_d1pz "
                         "[(1+z)/(1+z_p) - 1]; 'pivot': "
                         "b(z_p) and an exponent, and a too (the form "
                         "of runs before 2026-11-30)")
    ap.add_argument("--a-evolution", dest="a_evolution",
                    choices=A_EVOLUTION_CHOICES, default=None,
                    help="--joint, a free: 'anchored' (default): a at "
                         "the lowest and highest fitted z (a_zlo, a_zhi, "
                         "each with the a prior), so a stays inside its "
                         "prior at every z between; 'pivot': a(z_p) and an "
                         "exponent a_1 with the exponent prior, "
                         "a(z) = a(z_p) [(1+z)/(1+z_p)]^a_1. Ignored with "
                         "--slope-evolution pivot")
    ap.add_argument("--Mc-evolution", dest="mc_evolution",
                    choices=MC_EVOLUTION_CHOICES, default=None,
                    help="--joint, logMc free: 'fixed' (default) holds "
                         f"log10 Mc at z = {MC_FIXED_Z:g} at --Mc-fixed "
                         f"(default {MC_FIXED_LOGMC:g}) and samples only "
                         "the exponent logMc_1 (exponent prior), "
                         f"Mc(z) = Mc({MC_FIXED_Z:g}) [(1+z)/"
                         f"{1 + MC_FIXED_Z:g}]^logMc_1 (with --no-evolve "
                         "logMc: Mc fixed at that value at every z); "
                         "'anchored': log10 "
                         "Mc at the lowest and highest fitted z (logMc_zlo, "
                         "logMc_zhi, each with the logMc prior; runs from "
                         "2026-12-02 to 2026-12-16); 'pivot': a free logMc "
                         "at z_p and an exponent (runs before 2026-12-02); "
                         "'vcirc': log10 Mc at z = "
                         f"{MC_FIXED_Z:g} held at --Mc-fixed and the "
                         "exponent derived, eps0_1 / a(z) - 3/2, as for "
                         "low-mass feedback set by the circular velocity")
    ap.add_argument("--Mc-fixed", dest="mc_fixed", type=float, default=None,
                    metavar="LOGMC",
                    help=f"--Mc-evolution fixed or vcirc: log10(Mc/Msun) at z = "
                         f"{MC_FIXED_Z:g} (default {MC_FIXED_LOGMC:g})")
    ap.add_argument("--logMc-prior", dest="logMc_prior", type=float,
                    nargs=2, default=None, metavar=("LO", "HI"),
                    help="flat prior Uniform(LO, HI) on log10(Mc/Msun) in "
                         "place of the default Gaussian Normal(11.5, 0.5) "
                         "(for --joint on each of logMc_zlo, logMc_zhi or on "
                         "logMc_0). Part of the run settings: runs made "
                         "before 2026-12-02 need --logMc-prior 8 14 (or, "
                         "before 2026-11-29, 10 14) to resume")
    ap.add_argument("--sigma-evolution", choices=SIGMA_EVOLUTION_CHOICES,
                    default=None,
                    help="--joint: how sigma_UV evolves with z. With "
                         "--sigma-mh (slope): 'linear' (default), "
                         "sigma_UV(10^10.5 Msun) = sigma_UV_0 + sigma_UV_d1pz "
                         "[(1+z)/(1+z_p) - 1] and the mass slope constant "
                         "in z; "
                         "'powerlaw': both a power law in (1+z); 'vcirc': "
                         "sigma_UV_0 + dsigma_UV_dlogvc log10(v_c/v_0), a "
                         "function of circular velocity alone (no evolution "
                         "parameter), v_0 being v_c at 10^10.5 Msun and z = "
                         f"{SIGMA_VCIRC_Z:g}; 'log1pz': sigma_UV_0 + mass slope "
                         "x log10(Mh/10^10.5) + dsigma_UV_dlog1pz "
                         f"log10((1+z)/{1 + SIGMA_VCIRC_Z:g}), prior "
                         f"{SIGMA_Z_SLOPE_PRIOR!r}; 'duty' (only with --Mc-evolution "
                         "vcirc): sigma_UV_0 in quadrature with 2.5 log10(1 + eta) "
                         "sqrt(p (1-p)), with sigma_UV_0 constant, p = "
                         "f_duty and eta = "
                         "(v_c/v_0)^(-3a) the mass loading of the feedback "
                         "that sets the knee, v_0 being v_c of the knee at z = "
                         f"{MC_FIXED_Z:g}. With "
                         "--sigma-mh anchors: 'shared' (default): each "
                         "anchor at z_p, with one exponent sigma_UV_1 for "
                         "the whole line; 'anchored': each at the lowest "
                         "and highest fitted z (sigma_UV_Mlo_zlo, _zhi, "
                         "sigma_UV_Mhi_zlo, _zhi, each with the sigma_UV "
                         "prior). Constant sigma_UV: 'powerlaw' (default) "
                         "or 'linear'")
    ap.add_argument("--f-duty", dest="f_duty", default=None, metavar="P",
                    help="--sigma-evolution duty: fix the duty cycle at P in "
                         "[0, 1]; 'free' (default) fits it with prior "
                         f"{F_DUTY_PRIOR!r}. Folders get _fduty=P if fixed")
    ap.add_argument("--sigma-uv0", dest="sigma_uv0", default=None,
                    metavar="MAG",
                    help="--sigma-evolution duty: fix the constant term "
                         f"sigma_UV_0 at MAG >= 0 (default {SIGMA_UV0:g}), or "
                         "'free' to fit it (prior Uniform(0, 10), or "
                         "--sigma-prior). Folders get _sigmaUV0=MAG if fixed")
    ap.add_argument("--sigma-prior", dest="sigma_prior", type=float,
                    nargs=2, default=None, metavar=("LO", "HI"),
                    help="flat prior Uniform(LO, HI) on every scatter value "
                         "(sigma_UV, or the sigma_UV anchors; in joint fits "
                         "on each value at z_p, z_lo or z_hi) in place of "
                         "Uniform(--sigma-min, 10) (Uniform(1e-3, 10) "
                         "with --sigma-min 0), e.g. --sigma-prior 0.3 1.5. "
                         "Adds _sigmaPrior=LO-HI to the folder name")
    ap.add_argument("--sigma-min", dest="sigma_min", type=float,
                    default=None, metavar="SIGMA",
                    help="floor of the scatter sigma_UV(Mh) in mag, "
                         "approached smoothly by a softplus of width 0.05 "
                         f"(default {SIGMA_MIN:g}; also for a constant "
                         "sigma_UV). 0: no floor, as in runs before "
                         "2026-12-16. Also the lower bound of the scatter "
                         "priors, Uniform(SIGMA, 10), unless --sigma-prior. "
                         "Part of the run settings; a floor "
                         "adds _sigmaMin=SIGMA to the folder name")
    ap.add_argument("--tvir-min", dest="tvir_min", type=float, nargs="?",
                    const=1e4, default=0.0, metavar="T",
                    help="no galaxies in haloes below virial temperature T "
                         "in K (1e4, the atomic-cooling limit, if T is not "
                         "given); the minimum halo mass falls as "
                         "(1+z)^(-3/2). Part of the run settings; adds "
                         "_TvirMin=T to the folder name. Default: no limit")
    ap.add_argument("--no-evolve", action="append", default=[],
                    metavar="NAME",
                    help="--joint: keep free parameter NAME constant in z "
                         "(exponent fixed at 0). Repeatable")
    ap.add_argument("--lit", nargs="*", default=None, metavar="NAME",
                    help="also fit literature UVLFs: with no NAME, the "
                         "defaults of each bin ("
                         + "; ".join(f"z={z:g}: {', '.join(n)}"
                                     for z, n in DEFAULT_LITERATURE.items())
                         + "); or the named sets, any of "
                         + ", ".join(LITERATURE)
                         + ". Default: EPOCHS-v2 only")
    lit_blurb = {
        "bouwens21": "the Bouwens+21 HST UVLF (z ~ 2-10)",
        "bowler15": "the Bowler+15 UltraVISTA + UDS bright end (z ~ 6)",
        "stefanon19": "the Stefanon+19 UltraVISTA bright end (z ~ 8-9)",
        "bowler20": "the Bowler+20 UltraVISTA + VIDEO bright end (z ~ 8-9)",
    }
    for opt, name in EXTRA_LIT.items():
        ap.add_argument(f"--{opt}", nargs="*", type=float, default=None,
                        metavar="Z",
                        help=f"--joint: also fit {lit_blurb[opt]} (not by "
                             "default), at its redshifts Z (with no Z: all "
                             "of " + ", ".join(
                                 f"{z:g}" for z in literature_redshifts(name))
                             + "). Those within 0.5 of a fitted EPOCHS-v2 "
                             "bin are fitted in that bin, as a --lit set; "
                             "the others become bins of their own. The "
                             "pivot --z-pivot then defaults to the lowest "
                             "fitted z, and the anchored parameters (Mc, a, "
                             "b) are given at the lowest and highest fitted "
                             f"z. For single-z fits use --lit {name}")
    args = ap.parse_args()
    args.redshifts = parse_redshifts(args.z)
    # one name per dust model, so --dust default and --dust b14epochs share
    # an output folder
    args.dust = DUST_ALIASES.get(args.dust, args.dust)
    if args.dust_c0 is not None or args.dust_c1 is not None:
        if args.dust == "none":
            ap.error("--dust-C0 and --dust-C1 need a dust law, not --dust "
                     "none")
        if args.dust_c0 is not None and not np.isfinite(args.dust_c0):
            ap.error("--dust-C0 needs a finite number")
        if args.dust_c1 is not None and not 0.0 < args.dust_c1 < np.inf:
            ap.error("--dust-C1 needs a number > 0")
        args.dust = dust_name(args.dust, args.dust_c0, args.dust_c1)
    if args.lit:
        unknown = [n for n in args.lit if n not in LITERATURE]
        if unknown:
            ap.error(f"--lit {', '.join(unknown)}: unknown; choose from "
                     f"{', '.join(LITERATURE)}")
        args.lit = list(dict.fromkeys(args.lit))
    # --bouwens21 etc.: args.extra_lit = {set name: [tabulated z, ...]}
    args.extra_lit = {}
    for opt, name in EXTRA_LIT.items():
        sel = getattr(args, opt)
        if sel is None:
            continue
        if not args.joint:
            ap.error(f"--{opt} only applies to --joint fits (for a "
                     f"single-z fit use --lit {name})")
        tab = literature_redshifts(name)
        bad = [z for z in sel if not any(np.isclose(z, t) for t in tab)]
        if bad:
            ap.error(f"--{opt} {' '.join(f'{z:g}' for z in bad)}: not a "
                     f"{name} redshift; choose from "
                     f"{', '.join(f'{z:g}' for z in tab)}")
        if args.lit and name in args.lit:
            ap.error(f"give {name} with --{opt} or --lit, not both")
        args.extra_lit[name] = sorted(
            {t for t in tab if not sel or any(np.isclose(z, t)
                                              for z in sel)})
    n_bins = len(set(args.redshifts) | set(literature_only_bins(
        args.extra_lit, args.redshifts)))
    if args.joint and n_bins < 2 and args.extra_lit:
        ap.error("literature with a single bin: fit it without --joint, "
                 "with --lit")
    if args.joint and n_bins < 2:
        # One bin: nothing to evolve. Run the ordinary single-z fit.
        print(f"--joint with one bin (z = {args.redshifts[0]:g}): fitting it "
              "without redshift evolution (the single-z fit)"
              + ("; --no-evolve ignored" if args.no_evolve else ""))
        args.joint, args.no_evolve = False, []
    if args.z_pivot is None:
        # with --bouwens21 etc.: the lowest fitted redshift
        args.z_pivot = (min(set(args.redshifts) | set(literature_only_bins(
            args.extra_lit, args.redshifts))) if args.extra_lit
            else Z_PIVOT_DEFAULT)
    if args.no_evolve and not args.joint:
        ap.error("--no-evolve only applies to --joint fits")
    if args.slope_evolution is not None and not args.joint:
        ap.error("--slope-evolution only applies to --joint fits")
    if args.evolution is not None and not args.joint:
        ap.error("--evolution only applies to --joint fits")
    if args.evolution is None:
        args.evolution = "powerlaw"
    if args.slope_evolution is None:
        args.slope_evolution = "ratio"
    if args.slope_evolution == "linear" and args.evolution != "linear":
        ap.error("--slope-evolution linear needs --evolution linear")
    if args.mc_evolution is not None and not args.joint:
        ap.error("--Mc-evolution only applies to --joint fits")
    if args.mc_evolution is None:
        args.mc_evolution = "fixed"
    if args.mc_evolution == "vcirc":
        if "logMc" not in args.free:
            ap.error("--Mc-evolution vcirc needs --free logMc")
        if "logMc" in args.no_evolve:
            ap.error("--Mc-evolution vcirc sets the evolution of Mc: drop "
                     "--no-evolve logMc")
        if any(f.partition("=")[0].strip() == "eps0" for f in args.fix):
            ap.error("--Mc-evolution vcirc takes the Mc exponent from that "
                     "of eps0: eps0 must be free (--no-evolve eps0 for an "
                     "exponent of 0)")
        if args.evolution != "powerlaw":
            ap.error("--Mc-evolution vcirc needs --evolution powerlaw")
    if args.a_evolution is not None and not args.joint:
        ap.error("--a-evolution only applies to --joint fits")
    if args.a_evolution is None:
        args.a_evolution = "anchored"
    if args.mc_fixed is not None and not (args.joint
                                          and args.mc_evolution in (
                                              "fixed", "vcirc")):
        ap.error("--Mc-fixed only applies to --joint --Mc-evolution fixed "
                 "or vcirc")
    if args.mc_fixed is None:
        args.mc_fixed = MC_FIXED_LOGMC
    if args.exponent_prior is not None:
        if not args.joint:
            ap.error("--exponent-prior only applies to --joint fits")
        if not args.exponent_prior[0] < 0.0 < args.exponent_prior[1]:
            ap.error("--exponent-prior LO HI needs LO < 0 < HI (an exponent "
                     "of 0, no evolution, must lie inside the prior)")
    if args.logMc_prior is not None and not (
            args.logMc_prior[0] < args.logMc_prior[1]):
        ap.error("--logMc-prior LO HI needs LO < HI")
    forms = SIGMA_EVOLUTION_FORMS[args.sigma_mh]
    if args.joint and args.evolution == "linear":
        # sigma_UV is linear in 1+z like eps0 and Mc; the two-anchor scatter has
        # only power-law forms
        if args.sigma_mh == "anchors":
            ap.error("--sigma-mh anchors has only power-law redshift forms: "
                     "use --sigma-mh slope (linear in 1+z with --evolution "
                     "linear) or --evolution powerlaw")
        forms = ("linear",)
    if args.sigma_evolution is not None:
        if not args.joint:
            ap.error("--sigma-evolution only applies to --joint fits")
        if args.sigma_evolution not in forms:
            ap.error(f"--sigma-evolution {args.sigma_evolution}: with "
                     + (f"--sigma-mh {args.sigma_mh}" if args.sigma_mh
                        else "a constant sigma_UV")
                     + f" choose one of {', '.join(forms)}")
        if args.sigma_evolution == "anchored" and "sigma_UV" in args.no_evolve:
            ap.error("--sigma-evolution anchored evolves sigma_UV with z; "
                     "--no-evolve sigma_UV already keeps both anchors "
                     "constant in z (and so inside their prior)")
        if args.sigma_evolution == "duty":
            if args.mc_evolution != "vcirc":
                ap.error("--sigma-evolution duty needs --Mc-evolution vcirc")
            if set(args.no_evolve) & {"sigma_UV", SIGMA_SLOPE}:
                ap.error("--sigma-evolution duty sets the evolution of "
                         "sigma_UV: drop --no-evolve sigma_UV")
        if args.sigma_evolution == "log1pz" and "sigma_UV" in args.no_evolve:
            ap.error("--sigma-evolution log1pz evolves sigma_UV: drop "
                     "--no-evolve sigma_UV")
        if args.sigma_evolution in ("vcirc", "duty"):
            if "sigma_UV" in args.no_evolve:
                ap.error("--sigma-evolution vcirc sets the evolution of "
                         "sigma_UV: drop --no-evolve sigma_UV")
            if any(f.partition("=")[0].strip() in ("sigma_UV", SIGMA_SLOPE)
                   for f in args.fix):
                ap.error(f"--sigma-evolution {args.sigma_evolution} sets "
                         "sigma_UV and its slope: they cannot be fixed")
    if args.sigma_evolution is None:
        args.sigma_evolution = forms[0]
    for dest, default, high in (("f_duty", "free", 1.0),
                                ("sigma_uv0", SIGMA_UV0, np.inf)):
        opt, value = "--" + dest.replace("_", "-"), getattr(args, dest)
        if args.sigma_evolution != "duty":
            if value is not None:
                ap.error(f"{opt} only applies to --sigma-evolution duty")
            continue
        value = default if value is None else value
        if value == "free":
            setattr(args, dest, None)   # fitted
            continue
        try:
            value = float(value)
        except ValueError:
            value = np.nan
        if not (0.0 <= value <= high and np.isfinite(value)):
            ap.error(f"{opt} needs a number "
                     + ("in [0, 1]" if high == 1.0 else ">= 0") + " or 'free'")
        setattr(args, dest, value)
    if (args.sigma_evolution == "duty" and args.sigma_uv0 is not None
            and args.sigma_prior is not None):
        ap.error("--sigma-prior with --sigma-evolution duty needs "
                 "--sigma-uv0 free")
    if args.d1pz_prior is not None:
        if not (args.joint and (args.evolution == "linear"
                                or args.sigma_evolution == "linear")):
            ap.error("--d1pz-prior only applies to --joint fits with "
                     "--evolution linear or --sigma-evolution linear")
        if not args.d1pz_prior[0] < 0.0 < args.d1pz_prior[1]:
            ap.error("--d1pz-prior LO HI needs LO < 0 < HI")
    if args.sigma_prior is not None and not (
            0.0 <= args.sigma_prior[0] < args.sigma_prior[1]):
        ap.error("--sigma-prior LO HI needs 0 <= LO < HI")
    if args.sigma_min is None:
        args.sigma_min = SIGMA_MIN
    if not args.sigma_min >= 0.0:
        ap.error("--sigma-min needs SIGMA >= 0")
    if not 0.0 <= args.tvir_min < np.inf:
        ap.error("--tvir-min needs T >= 0")
    if args.ns_slices is not None:
        if args.ns_slices < 1:
            ap.error("--ns-slices must be a positive integer")
        if args.ns_sample not in ("rslice", "slice"):
            ap.error("--ns-slices only applies to --ns-sample rslice or slice "
                     f"(got --ns-sample {args.ns_sample})")
        if args.sampler != "dynesty":
            ap.error("--ns-slices only applies to --sampler dynesty")
    return args


def run_redshift(args):
    """Fit one redshift bin, ``args.z``, writing the fit and plots.

    Returns how the posterior was obtained: "run" (sampled now),
    "interrupted" (Ctrl-C / SIGTERM: the fit and plots are still written),
    "converged" or "cap" (complete checkpoint, nothing sampled), or "empty"
    (interrupted before any step was saved).
    """
    z = args.z
    spec = fixed_spec(args.fix, args.free, args.satellites, args.sigma_mh,
                      args.sigma_prior, args.sigma_min, args.tvir_min)
    print_mh_min(args, [args.z])

    shuntov = shuntov25_values(z, args.shuntov)
    ref = shuntov_label(args.shuntov)
    print(f"{ref} parameters" + (f" at z={z:g}:" if args.shuntov ==
                                 "evo" else " (Table 2 medians):"))
    for name, val in shuntov.items():
        if name in sigma_unused(spec):
            state = ("not used: constant sigma_UV (--sigma-mh to fit it)"
                     if spec.sigma_mh is None else
                     f"not used with --sigma-mh {spec.sigma_mh}")
        elif name not in fit_names(spec):
            state = "not used: no satellites"
        elif name not in spec:
            state = "free (start)"
        elif spec[name] is None:
            state = "fixed"
        else:
            state = f"NOT USED: fixed to {spec[name]:g}"
        print(f"  {name:>9s} = {val:.4f}  [{state}]")

    data_all = load_austin26_uvlf(z)
    data_fit = load_austin26_uvlf(z, muv_max=args.muv_max)
    dataset = Dataset.uvlf(
        z=z, MUV=data_fit["MUV"], phi=data_fit["phi"],
        sigma_low=data_fit["phi_err_low"], sigma_upp=data_fit["phi_err_upp"],
        dMUV=data_fit["dMUV"], label=f"EPOCHS-v2 UVLF z={z:g}")
    print(f"Fitting {dataset.data.size} of {len(data_all['MUV'])} UVLF bins "
          f"(M_UV <= {args.muv_max}), model bin-averaged over "
          f"dMUV = {dataset.dMUV:g} mag")
    lit = literature_sets(args.lit, z, args.muv_max)

    params = build_parameters(shuntov, spec, priors=param_priors(args))
    record = params_record(params, spec, z, args.shuntov)
    settings = sampler_settings(args, {**run_settings(args, params, dataset),
                                       **literature_settings(lit)})
    data_rec = data_record(data_fit, args.muv_max)
    if args.outdir is None:
        root = sampler_root(output_root([d["name"] for _, d in lit]), args)
        print(f"Choosing the output folder in {root}:")
        fixed_dir, how = choose_outdir(root, spec, record, z,
                                       args.shuntov, args.dust)
        print(f"  using {fixed_dir.name} ({how})")
        args.outdir, how = choose_run_dir(fixed_dir, z_folder(z), settings,
                                          data_rec, sampler=args.sampler)
        print(f"  using {args.outdir.name} ({how})")
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {args.outdir}")
    params_path = args.outdir / "params.h5"
    stored_data = read_data(params_path)
    if stored_data is not None and not data_matches(stored_data, data_rec):
        raise SystemExit(
            f"{params_path} holds different fitted data from this run; use "
            "another --outdir (or omit it to choose a folder automatically).")
    write_params(params_path, record,
                 nwalkers=(args.nwalkers if args.sampler == "emcee"
                           else None))
    write_data(params_path, data_rec)
    write_literature(params_path, lit)
    print(f"Fixed parameter values, priors, nwalkers and the "
          f"{len(data_rec['MUV'])} fitted data points saved to {params_path}"
          + (" (literature points: group literature)" if lit else ""))
    like = GaussianLikelihood(
        [dataset] + [ds for ds, _ in lit],
        ModelParametrization("fixed_z", params,
                             sigma_anchors=spec.sigma_mh == "anchors"),
        hmf_points=args.hmf_points,
        model_kwargs=model_kwargs(args))
    ctx = dict(args=args, shuntov=shuntov, ref=ref, like=like, spec=spec,
               dataset=dataset, data_all=data_all, params=params, lit=lit)
    return run_chain(
        args, params, like, settings, ref, shuntov,
        plot_paths=[args.outdir / f"{kind}.pdf"
                    for kind in plot_kinds(like)],
        plot_fn=lambda result, burnin, ck: make_plots(
            result, burnin, ck, ctx, n_draws=args.plot_draws)[1])


# ---------------------------------------------------------------------------
# Nested sampling with dynesty (--sampler dynesty)
# ---------------------------------------------------------------------------
# A dynesty run lives in its own output tree, examples/outputs/dynesty/
# <data>_UVLF/..., laid out like the emcee one (examples/outputs/<data>_UVLF/
# ...), so the two never share a folder. Files in the run folder:
#   nested_state.json        run settings (as chain.h5's for emcee), whether
#                            the run is complete, ln Z and run statistics,
#                            and one entry per session (start/end/status)
#   dynesty_checkpoint.pkl   full sampler state, rewritten every
#                            --checkpoint-every seconds and at the end
#   nested_results.pkl       dynesty Results of the finished run (pickle)
#   posterior.npz            equal-weight posterior samples and ln Z
#                            (InferenceResult.save; readable without dynesty)
#   nested_run.pdf           dynesty run plot (replaces convergence.pdf)
NESTED_DIR = "dynesty"
NESTED_STATE = "nested_state.json"
NESTED_CHECKPOINT = "dynesty_checkpoint.pkl"
NESTED_RESULTS = "nested_results.pkl"
NESTED_POSTERIOR = "posterior.npz"
NESTED_RUN_PLOT = "nested_run.pdf"


def sampler_settings(args, settings):
    """Run settings for ``args.sampler``. emcee's are returned unchanged (so
    existing chains still match); dynesty's drop ``nwalkers`` and add the
    nested-sampling settings that define the run. ``--dlogz`` is not one of
    them: like ``--nsteps`` for emcee, it only sets when to stop."""
    import json

    if args.sampler == "emcee":
        return settings
    out = {k: v for k, v in settings.items() if k != "nwalkers"}
    out.update(sampler="dynesty", nlive=args.nlive, ns_bound=args.ns_bound,
               ns_sample=args.ns_sample, ns_slices=args.ns_slices)
    return json.loads(json.dumps(out))


def sampler_root(root, args):
    """Output root for ``args.sampler``: ``root`` (emcee), e.g.
    ``examples/outputs/EPOCHS_DR2_UVLF``, or the same data folder under
    ``examples/outputs/dynesty/`` (nested sampling), e.g.
    ``examples/outputs/dynesty/EPOCHS_DR2_UVLF``."""
    if args.sampler != "dynesty":
        return root
    return root.parent / NESTED_DIR / root.name


def read_nested_state(run_dir):
    """The run's ``nested_state.json`` as a dict, or None if absent."""
    import json

    path = Path(run_dir) / NESTED_STATE
    return json.loads(path.read_text()) if path.exists() else None


def write_nested_state(run_dir, state):
    """Write ``nested_state.json`` atomically (temporary file + rename)."""
    import json

    path = Path(run_dir) / NESTED_STATE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    tmp.replace(path)


def nested_state_summary(run_dir):
    """``(progress, stored settings)`` of a dynesty run folder, as
    :func:`checkpoint_state` for emcee: progress is None if the folder has
    no run, 0 if one was set up but nothing was saved yet, else 1."""
    state = read_nested_state(run_dir)
    if state is None:
        return None, None
    done = (state.get("completed")
            or (Path(run_dir) / NESTED_CHECKPOINT).exists())
    return (1 if done else 0), state.get("settings")


def nested_result(res, params, seed):
    """Equal-weight posterior (an :class:`InferenceResult`) from dynesty
    Results, so every plot can treat its samples as an ordinary chain."""
    from dynesty.utils import resample_equal
    from halogal.inference import InferenceResult

    logz = float(res.logz[-1])
    weights = np.exp(res.logwt - res.logz[-1])
    weights /= weights.sum()
    samples = resample_equal(res.samples, weights,
                             rstate=np.random.default_rng(seed))
    extras = {
        "n_iterations": int(res.niter),
        "nlive": int(res.nlive),
        "ncall": int(np.sum(res.ncall)),
        "information": float(res.information[-1]),
        "efficiency": float(res.eff),
        "ess": float(1.0 / np.sum(weights ** 2)),   # Kish effective size
        "converged": True,
    }
    return InferenceResult(names=params.names, samples=samples,
                           parameter_set=params, log_evidence=logz,
                           log_evidence_err=float(res.logzerr[-1]),
                           extras=extras, backend="dynesty")


def provisional_nested_result(checkpoint, params, seed):
    """``(result, res)``: the provisional posterior of an unfinished dynesty
    run, from its checkpoint, or ``(None, None)`` if there is none yet.

    The sampler is restored and its live points added to the dead points
    as dynesty does when a run stops (the remaining prior volume shared
    among them), so the samples and ln Z are those the run would give if it
    stopped at the checkpoint: the posterior is roughly right once the bulk
    of its mass has been passed (remaining dlogz of order 1 or less), and
    ln Z is underestimated by up to the remaining dlogz.
    ``result.extras`` has ``converged=False`` and ``dlogz_remaining``, the
    stopping criterion at the checkpoint (``--dlogz`` for a finished run).
    The checkpoint itself is not changed."""
    from dynesty.utils import restore_sampler

    if not Path(checkpoint).exists():
        return None, None
    sampler = restore_sampler(str(checkpoint))
    if not len(sampler.saved_run["logz"]):
        return None, None
    logz = sampler.saved_run["logz"][-1]
    logvol = sampler.saved_run["logvol"][-1]
    dlogz_left = float(np.logaddexp(0.0, np.max(sampler.live_logl) + logvol
                                    - logz))
    if not sampler.added_live:   # already added if the run had just ended
        for _ in sampler.add_live_points():   # a generator: run it through
            pass
    res = sampler.results
    result = nested_result(res, params, seed)
    result.extras.update(converged=False, dlogz_remaining=dlogz_left)
    return result, res


def run_nested(args, params, like, settings, plot_paths, plot_fn):
    """Nested sampling (``--sampler dynesty``) in ``args.outdir``: start,
    or resume from the checkpoint, run to ``--dlogz``, then write the fit,
    ln Z and the plots. The dynesty counterpart of :func:`run_chain`.

    Termination-safe: the sampler state is checkpointed every
    ``--checkpoint-every`` seconds (atomically), so after Ctrl-C, ``kill``
    (SIGTERM, also SLURM's walltime signal) or even ``kill -9``, re-running
    the same command continues from the last checkpoint. After Ctrl-C or
    ``kill`` the fit and plots are still made, as for emcee, from the
    provisional posterior at the last checkpoint
    (:func:`provisional_nested_result`), marked as unfinished; nothing that
    a finished run writes (posterior.npz, nested_results.pkl, completed in
    nested_state.json) is written.
    Returns "run", "converged" (already complete), or "interrupted".
    """
    import pickle
    import time

    outdir = args.outdir
    checkpoint = outdir / NESTED_CHECKPOINT
    results_path = outdir / NESTED_RESULTS
    plot_paths = [p.with_name(NESTED_RUN_PLOT) if p.name == "convergence.pdf"
                  else p for p in plot_paths]
    now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731

    if (outdir / "chain.h5").exists():
        raise SystemExit(
            f"{outdir} holds an emcee chain (chain.h5): nested-sampling runs "
            "never share a folder with emcee ones. Omit --outdir (dynesty runs "
            f"then go in outputs/{NESTED_DIR}/<data>_UVLF/...) or give another "
            "one.")
    state = read_nested_state(outdir)
    if state is not None and state.get("settings") != settings:
        stored = state.get("settings") or {}
        lines = "\n".join(
            f"  {k}: run {stored.get(k)!r}  vs  now {settings.get(k)!r}"
            for k in sorted(set(stored) | set(settings))
            if stored.get(k) != settings.get(k))
        raise SystemExit(
            f"Refusing to resume the nested-sampling run in {outdir}: it was "
            f"run with different settings:\n{lines}\nUse another --outdir, or "
            "delete the folder to start afresh.")
    if state is None:
        if checkpoint.exists():
            raise SystemExit(
                f"{checkpoint} exists but {outdir / NESTED_STATE} does not, so "
                "its settings are unknown; delete it to start afresh.")
        state = {"settings": settings, "completed": False, "sessions": []}
        write_nested_state(outdir, state)

    if state.get("completed") and results_path.exists():
        source = "converged"
        print(f"Nested sampling already complete (dlogz < {state['dlogz']:g}):"
              " making the fit from its results without sampling.")
        if args.dlogz < state["dlogz"]:
            warnings.warn(
                f"--dlogz {args.dlogz:g} is tighter than the {state['dlogz']:g} "
                "this run finished at; a finished run is not extended. Use "
                "another --outdir (or delete this folder) to rerun.",
                RuntimeWarning)
        with open(results_path, "rb") as fh:
            res = pickle.load(fh)
    else:
        resumed = checkpoint.exists()
        print(("Resuming nested sampling from " + str(checkpoint)
               + " (--nlive, --ns-bound, --ns-sample, --ns-slices and --seed "
               "are those of "
               f"the checkpointed run; it now uses {args.processes} "
               "process(es))") if resumed else
              f"Starting nested sampling: nlive={args.nlive}, "
              f"bound={args.ns_bound}, sample={args.ns_sample}"
              + (f", slices={args.ns_slices}" if args.ns_slices else ""))
        print(f"dynesty: stop at dlogz < {args.dlogz:g}, processes="
              f"{args.processes}, checkpoint every {args.checkpoint_every:g} s "
              f"to {checkpoint}. Ctrl-C / kill stops it; re-run the same "
              "command to resume.", flush=True)
        state["sessions"].append({"started": now(), "resumed": resumed,
                                  "processes": args.processes,
                                  "dlogz": args.dlogz})
        write_nested_state(outdir, state)
        t0 = time.time()
        try:
            out = DynestySampler(params, like).run(
                nlive=args.nlive,
                processes=args.processes if args.processes > 1 else None,
                dlogz=args.dlogz, print_progress=True, seed=args.seed,
                checkpoint_file=checkpoint,
                checkpoint_every=args.checkpoint_every, resume=True,
                bound=args.ns_bound, sample=args.ns_sample,
                slices=args.ns_slices)
        except KeyboardInterrupt:
            state["sessions"][-1].update(ended=now(), status="interrupted",
                                         wall_s=round(time.time() - t0, 1))
            write_nested_state(outdir, state)
            saved = (f"the sampler state saved at the last checkpoint (written "
                     f"every {args.checkpoint_every:g} s) is in {checkpoint}"
                     if checkpoint.exists() else
                     "no checkpoint had been written yet")
            print(f"\nInterrupted: {saved}. Re-run the same command to "
                  "resume.", flush=True)
            try:
                result, res = provisional_nested_result(checkpoint, params,
                                                        args.seed)
            except Exception as exc:   # an unreadable checkpoint: no plots
                print(f"Could not build a provisional posterior from "
                      f"{checkpoint} ({type(exc).__name__}: {exc}); no fit "
                      "or plots are written.")
                return "interrupted"
            if result is None:
                print("No iterations were saved yet: no fit or plots.")
                return "interrupted"
            ex = result.extras
            print(f"Building the fit and plots from the PROVISIONAL posterior "
                  f"at the last checkpoint: {ex['n_iterations']} iterations, "
                  f"remaining dlogz = {ex['dlogz_remaining']:.3g} (the run "
                  f"stops at < {args.dlogz:g}). ln Z and the posterior are "
                  "not final.", flush=True)
            print(result)
            print(f"ln Z (provisional) = {result.log_evidence:.3f} +- "
                  f"{result.log_evidence_err:.3f} | effective sample size: "
                  f"{ex['ess']:.0f}")
            gof = goodness_of_fit(like.chi2(result.median_params()),
                                  like.ndata, len(result.names))
            print(f"At the posterior median: chi2 = {gof['chi2']:.2f} for "
                  f"{like.ndata} points - {len(result.names)} free = "
                  f"{gof['dof']} dof; reduced chi2 = {gof['chi2_red']:.2f}; "
                  f"p-value = {gof['p_value']:.3g} ({gof['n_sigma']:.1f} "
                  "sigma)")
            print("Making plots (provisional)...", flush=True)
            plot_fn(result, 0, None)
            from dynesty import plotting as dyplot
            fig, _ = dyplot.runplot(res)
            fig.savefig(outdir / NESTED_RUN_PLOT, bbox_inches="tight")
            plt.close(fig)
            print("Saved " + ", ".join(str(p) for p in plot_paths))
            return "interrupted"
        res = out.extras["results"]
        tmp = results_path.with_name(results_path.name + ".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(res, fh)
        tmp.replace(results_path)
        state["sessions"][-1].update(ended=now(), status="completed",
                                     wall_s=round(time.time() - t0, 1))
        state.update(
            completed=True, dlogz=args.dlogz, logz=float(res.logz[-1]),
            logz_err=float(res.logzerr[-1]), niter=int(res.niter),
            ncall=int(np.sum(res.ncall)),
            information=float(res.information[-1]), eff=float(res.eff))
        write_nested_state(outdir, state)
        source = "run"

    # ---- the fit ---------------------------------------------------------
    result = nested_result(res, params, args.seed)
    result.save(str(outdir / NESTED_POSTERIOR))
    ex = result.extras
    print(result)
    print(f"ln Z = {result.log_evidence:.3f} +- {result.log_evidence_err:.3f} "
          f"| iterations: {ex['n_iterations']} | likelihood calls: "
          f"{ex['ncall']} | information H = {ex['information']:.2f} nats | "
          f"effective sample size: {ex['ess']:.0f}")
    gof = goodness_of_fit(like.chi2(result.median_params()),
                          like.ndata, len(result.names))
    print(f"At the posterior median: chi2 = {gof['chi2']:.2f} for "
          f"{like.ndata} points - {len(result.names)} free = "
          f"{gof['dof']} dof; reduced chi2 = {gof['chi2_red']:.2f}; "
          f"p-value = {gof['p_value']:.3g} ({gof['n_sigma']:.1f} sigma)")

    # ---- the plots -------------------------------------------------------
    if (source == "converged" and not args.replot
            and all(p.exists() for p in plot_paths)):
        print("Nested sampling already complete and its plots exist: not "
              "remaking them (use --replot to force).")
        return source
    print("Making plots...", flush=True)
    plot_fn(result, 0, None)   # no chain: no burn-in, no convergence plot
    from dynesty import plotting as dyplot
    fig, _ = dyplot.runplot(res)
    fig.savefig(outdir / NESTED_RUN_PLOT, bbox_inches="tight")
    plt.close(fig)
    print("Saved " + ", ".join(str(p) for p in plot_paths))
    return source


def run_chain(args, params, like, settings, ref, ref_named, plot_paths,
              plot_fn):
    """Sample (or resume) the chain in ``args.outdir``, then write the fit
    and plots. Shared by the single-redshift and joint fits.

    ``ref_named`` is the reference (Shuntov+25) parameter dict whose
    log-likelihood is printed; ``plot_fn(result, burnin, checkpoint)`` makes
    the plots (``plot_paths``) and returns :func:`plot_convergence`'s summary.
    Returns how the posterior was obtained (see :func:`run_redshift`).
    """
    print(f"Log-likelihood at {ref} values:", like.check(ref_named))
    if args.sampler == "dynesty":
        return run_nested(args, params, like, settings, plot_paths, plot_fn)
    if any((args.outdir / f).exists() for f in (NESTED_STATE,
                                                NESTED_CHECKPOINT)):
        raise SystemExit(
            f"{args.outdir} holds a nested-sampling (dynesty) run: emcee "
            "chains never share a folder with dynesty ones. Use --sampler "
            "dynesty to continue it, or give another --outdir.")
    params_path = args.outdir / "params.h5"
    converge = not args.no_converge
    checkpoint = args.outdir / "chain.h5"
    start_step, already_converged = prepare_checkpoint(
        checkpoint, settings, params.ndim)
    remaining = args.nsteps - start_step
    if start_step:
        print(f"Resuming {checkpoint} at step {start_step} (settings match).")

    # How the posterior is obtained: "run" (sampled now), "interrupted",
    # "converged" (checkpoint already converged) or "cap" (already at
    # --nsteps); the last two re-make the fit and plots without sampling.
    if already_converged:
        source = "converged"
        print("Checkpoint already converged: making the fit from it without "
              "sampling.")
    elif remaining <= 0:
        source = "cap"
        print(f"Checkpoint already has {start_step} >= --nsteps "
              f"{args.nsteps} steps: making the fit and plots from it "
              "without sampling (raise --nsteps to continue).")
    else:
        source = "run"

    if source == "run":
        import h5py
        if start_step == 0:
            init_desc = (f"fiducial (Gaussian, fractional scatter "
                         f"{args.init_scatter:g}, about {ref})"
                         if args.init == "fiducial" else "prior (draws from "
                         "the priors)")
            print(f"Starting {args.nwalkers} walkers: {init_desc}")
            initial = initial_positions(args.init, params, like, args.nwalkers,
                                        args.seed, scatter=args.init_scatter)
            write_walker_start(
                params_path, initial, params.names, args.init, args.seed,
                scatter=args.init_scatter if args.init == "fiducial" else None)
            print(f"Starting walker positions saved to {params_path} "
                  "(group walker_start)")
            with h5py.File(checkpoint, "a") as f:
                f.attrs[INIT_ATTR] = init_desc
            start_note = f"; walkers started from {init_desc}"
        else:
            initial = None
            with h5py.File(checkpoint, "r") as f:
                init_desc = f.attrs.get(INIT_ATTR, "unknown")
            print(f"Resuming: walkers continue from step {start_step} (they "
                  f"were started from {init_desc}; --init is ignored)")
            start_note = ""
        start_note += f"; moves: {MOVES_HELP[args.moves]}"
        conv_log_path = args.outdir / "convergence.log"
        conv_log = ConvergenceLog(conv_log_path, params.names,
                                  args.check_every, start_step,
                                  start_note=start_note)
        print(f"Running emcee: nwalkers={args.nwalkers}, up to {remaining} "
              f"more steps (total cap {args.nsteps}"
              f"{', stopping at convergence' if converge else ''}), "
              f"processes={args.processes}, moves: {MOVES_HELP[args.moves]}, "
              f"checkpoint {checkpoint}")
        print(f"Convergence is logged every {args.check_every} steps to "
              f"{conv_log_path}. The fit and plots are made at the end, or "
              "after Ctrl-C / kill (SIGTERM).")
        try:
            result = EmceeSampler(params, like).run(
                nwalkers=args.nwalkers, nsteps=remaining, max_steps=remaining,
                convergence=converge, check_every=args.check_every,
                processes=args.processes if args.processes > 1 else None,
                seed=args.seed, progress=True, backend=str(checkpoint),
                initial=initial, moves=make_moves(args.moves),
                callback=conv_log, callback_every=args.check_every)
            run_converged = result.extras["converged"]
            if run_converged:
                mark_converged(checkpoint, result.extras["n_iterations"])
        except KeyboardInterrupt:
            source = "interrupted"
            print(f"\nInterrupted: building the fit from the chain saved so "
                  f"far in {checkpoint}")
    # Every fit is built from the checkpoint the same way: burn-in 2 tau and
    # thinning tau/2, as in galfind.
    converged = (source == "converged"
                 or (source == "run" and run_converged))
    result = result_from_checkpoint(checkpoint, params, converged=converged)
    if result is None:
        print("No steps were saved; nothing to fit or plot.")
        return "empty"

    # ---- the fit ---------------------------------------------------------
    ex = result.extras
    print(result)
    print(f"walkers: {ex['nwalkers']} | steps: {ex['n_iterations']} | "
          f"acceptance: {np.mean(ex['acceptance_fraction']):.3f} | "
          f"tau: {np.round(ex['autocorr_time'], 1)}")
    print(f"galfind burn-in/thinning: tau_max = {ex['tau_max']:.1f}"
          f"{'' if ex['tau_reliable'] else ' (fallback N/50: chain < 50 tau)'}"
          f", discard 2 tau = {ex['burnin']} steps, thin tau/2 = {ex['thin']}"
          f" -> {len(result.samples)} posterior samples")
    if source == "interrupted":
        warnings.warn(
            f"Run interrupted after {ex['n_iterations']} steps, before "
            "convergence; the fit uses the chain so far (burn-in and "
            "thinning as in galfind). Re-run the same command to resume.",
            RuntimeWarning)
    elif source == "cap" or (converge and not ex["converged"]):
        warnings.warn(
            f"Chain is at the {args.nsteps}-step cap WITHOUT having met the "
            "autocorrelation convergence criterion; raise --nsteps (the run "
            "resumes from the checkpoint).", RuntimeWarning)
    elif ex["converged"]:
        print("Converged (autocorrelation criterion met).")

    gof = goodness_of_fit(like.chi2(result.median_params()),
                          like.ndata, len(result.names))
    print(f"At the posterior median: chi2 = {gof['chi2']:.2f} for "
          f"{like.ndata} points - {len(result.names)} free = "
          f"{gof['dof']} dof; reduced chi2 = {gof['chi2_red']:.2f}; "
          f"p-value = {gof['p_value']:.3g} ({gof['n_sigma']:.1f} sigma)")

    # ---- the plots -------------------------------------------------------
    if (source == "converged" and not args.replot
            and all(p.exists() for p in plot_paths)):
        print("Checkpoint already converged and its plots exist: not "
              "remaking them (use --replot to force).")
        return source
    print("Making plots...", flush=True)
    conv = plot_fn(result, ex["burnin"], checkpoint)
    print(f"Convergence: N/(50 tau_max) = {conv['length_ratio']:.2f} "
          f"(need > 1), max dtau/tau = {conv['dtau']:.3f} (need < 0.01)")
    print("Saved " + ", ".join(str(p) for p in plot_paths))
    return source


def main():
    import copy

    args = parse_args()
    zs = args.redshifts
    print(f"Dust (--dust {args.dust}): {dust_model(args.dust)!r}")
    print("Satellites: " + ("on (--satellites)" if args.satellites
                            else "off (centrals only; --satellites to "
                                 "include them)"))
    print("Scatter: " + {
        None: "constant sigma_UV (--sigma-mh for sigma_UV(Mh))",
        "slope": "sigma_UV linear in log10 Mh, given at 10^10.5 Msun with a "
                 "slope (--sigma-mh slope)",
        "anchors": "sigma_UV linear in log10 Mh, given at 10^9.5 and "
                   "10^11.5 Msun (--sigma-mh anchors)"}[args.sigma_mh]
          + ("; each anchor at the lowest and highest z "
             "(--sigma-evolution anchored)"
             if args.joint and args.sigma_evolution == "anchored" else "")
          + ("; sigma_UV linear in 1+z about z_p, its mass slope constant in "
             "z (--sigma-evolution linear)"
             if args.joint and args.sigma_evolution == "linear" else "")
          + ("; a function of circular velocity alone, sigma_UV_0 + "
             "dsigma_UV_dlogvc x log10(v_c/v_0), v_0 = v_c(10^10.5 Msun, "
             f"z = {SIGMA_VCIRC_Z:g}) (--sigma-evolution vcirc)"
             if args.joint and args.sigma_evolution == "vcirc" else "")
          + ("; plus dsigma_UV_dlog1pz x log10((1+z)/"
             f"{1 + SIGMA_VCIRC_Z:g}), its mass slope constant in z "
             "(--sigma-evolution log1pz)"
             if args.joint and args.sigma_evolution == "log1pz" else "")
          + ("; replaced by sigma_UV_0 in quadrature with "
             "2.5 log10(1 + eta) sqrt(p (1-p)), "
             "sigma_UV_0 constant, p = f_duty, eta "
             "= (v_c/v_0)^(-3a), v_0 = v_c of the SFE knee at z = "
             f"{MC_FIXED_Z:g} (--sigma-evolution duty), f_duty "
             + ("free" if args.f_duty is None else f"= {args.f_duty:g} (fixed)")
             + ", sigma_UV_0 " + ("free" if args.sigma_uv0 is None else
                                  f"= {args.sigma_uv0:g} mag (fixed)")
             if args.joint and args.sigma_evolution == "duty" else "")
          + (f"; prior Uniform({args.sigma_prior[0]:g}, "
             f"{args.sigma_prior[1]:g}) (--sigma-prior)"
             if args.sigma_prior is not None else "")
          + (f"; floor {args.sigma_min:g} mag, approached smoothly "
             "(--sigma-min)" if args.sigma_min else "; no floor"))
    if args.joint:
        _sigterm_to_keyboardinterrupt()
        try:
            status = run_joint(args)
        except KeyboardInterrupt:
            status = "interrupted"
            print("\nInterrupted outside sampling: no fit written.")
        if status in ("interrupted", "empty"):
            sys.exit(130)
        return
    # Ctrl-C and kill (SIGTERM) both arrive as KeyboardInterrupt. During
    # sampling run_redshift catches it and still writes that bin's fit and
    # plots; either way the remaining bins are skipped and we exit with 130.
    _sigterm_to_keyboardinterrupt()
    if len(zs) > 1:
        print(f"Fitting {len(zs)} redshift bins in turn: "
              + ", ".join(f"{z:g}" for z in zs))
    done = []
    for i, z in enumerate(zs):
        a = copy.copy(args)
        a.z = z
        if args.outdir is not None and len(zs) > 1:
            a.outdir = args.outdir / z_folder(z)
        if len(zs) > 1:
            print(f"\n{'=' * 72}\n[{i + 1}/{len(zs)}] z = {z:g}\n{'=' * 72}")
        try:
            status = run_redshift(a)
        except KeyboardInterrupt:
            status = "interrupted"
            print(f"\nInterrupted at z = {z:g} (outside sampling: no fit "
                  "written for this bin).")
        done.append((z, status))
        if status in ("interrupted", "empty"):
            skipped = [f"{zz:g}" for zz in zs[i + 1:]]
            if skipped:
                print(f"Stopping: skipped z = {', '.join(skipped)}. Re-run "
                      "the same command to resume.")
            sys.exit(130)
    if len(zs) > 1:
        print("\nAll bins done: " + ", ".join(f"z={z:g} ({st})"
                                              for z, st in done))


if __name__ == "__main__":
    main()
