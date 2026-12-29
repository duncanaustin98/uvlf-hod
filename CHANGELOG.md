# Changelog

## 0.2.0 (unreleased)

### Added

- **`fit_uvlf.py --dust-C0 C0 --dust-C1 C1`**: the coefficients of `A_UV =
  max(0, C0 + C1 beta)` in any `--dust` law, in place of Meurer+99's 4.43 and
  1.99. Folders and the dust name get `_C0=<C0>_C1=<C1>`, unless both are
  Meurer+99's. `examples/shell_scripts/run_joint_emcee_dust_C0.sh` runs the
  fiducial joint emcee fit for a list of intrinsic slopes -C0/C1 at fixed C1.
- **`fit_uvlf.py --sigma-evolution log1pz`** (with `--sigma-mh`; the
  parameter `dsigma_UV_dlog1pz` of `ModelParametrization`): `sigma_UV(Mh, z) =
  sigma_UV_0 + dsigma_UV_dlogMh log10(Mh/10^10.5) + dsigma_UV_dlog1pz
  log10((1+z)/8)`, prior Uniform(-10, 10) on the new slope. Opt-in; folders get
  `_sigma=log1pz` and the run settings `"sigma_evolution": "log1pz"`.
- **UV scatter from feedback and a duty cycle**: `fit_uvlf.py
  --sigma-evolution duty` (only with `--Mc-evolution vcirc`;
  `ModelParametrization(..., knee_vcirc=True, sigma_duty=True)`,
  `UVHODModel(f_duty=, Mload=)`, `model.duty_cycle_scatter`): `sigma_UV^2
  = sigma_UV_0^2 + [2.5 log10(1 + eta)]^2 p (1-p)` with the mass loading `eta =
  (v_c/v_0)^(-3a)`, the inverse of the low-mass SFE, and v_0 the circular
  velocity of the SFE knee at z = 7, for haloes below the knee Mc(z); eta = 0
  above it. The constant `sigma_UV_0` is fixed at
  `--sigma-uv0` (default 0.3 mag), or fitted with `--sigma-uv0 free`
  (Uniform(0, 10)); the duty cycle p = `f_duty` is
  fitted (prior Uniform(0, 0.5), as p and 1-p are equivalent), or fixed with
  `--f-duty P`. Opt-in; folders get `_sigma=duty` (and `_fduty=<p>`,
  `_sigmaUV0=<s>` if fixed) and the run settings
  `"sigma_evolution": "duty"`.
- `CrossCorrelation` caches now also key on `sigma_min` and `Tvir_min`.
- **Minimum virial temperature of haloes hosting galaxies**: HOD models take
  `Tvir_min` (K; default 0, no limit), below which haloes have no centrals or
  satellites, and `fit_uvlf.py` takes `--tvir-min [T]` (1e4 K, the
  atomic-cooling limit, if no value is given). The minimum halo mass
  (`model.Mh_min`, `cosmology.virial_temperature_mass(T, z)`) falls as
  `(1+z)^(-3/2)`, ~1.3e8 M_sun at z = 7 for 1e4 K. Opt-in; folders get
  `_TvirMin=<T>` and the run settings `"tvir_min"`.
- **`fit_uvlf.py --sigma-evolution vcirc`** (with `--sigma-mh`;
  `ModelParametrization(..., sigma_vcirc=True)`): the UV scatter depends on
  halo circular velocity alone, `sigma_UV(Mh, z) = sigma_UV_0 + s
  log10(v_c/v_0)`, with `log10(v_c/v_0) = 1/3 log10(Mh/10^10.5) + 1/2
  log10((1+z)/8)`. The fitted slope s is `dsigma_UV_dlogvc` (mag per dex of
  v_c, prior Uniform(-6, 6)), in place of `dsigma_UV_dlogMh`; there is no
  evolution parameter. `sigma_UV_0` is the value at z = 7 whatever the pivot. Opt-in; folders get `_sigma=vcirc` and
  the run settings `"sigma_evolution": "vcirc"`.
- **`fit_uvlf.py --Mc-evolution vcirc`** (`ModelParametrization(...,
  knee_vcirc=True)`): the redshift exponent of the SFE knee is derived
  instead of sampled, `Mc(z) = Mc(7) [(1+z)/8]^gamma` with
  `gamma = eps0_1 / a - 3/2`, so that the low-mass efficiency depends on halo
  circular velocity alone (`eps ~ v_c^(3a)`, `v_c ~ Mh^(1/3) (1+z)^(1/2)`).
  If a evolves, a(z) enters gamma at each z. log10 Mc(7) is held at
  `--Mc-fixed` (11.8). Opt-in: needs `--free logMc`, a free eps0 and
  power-law evolution; folders get `_Mc=vcirc` and the run settings
  `"Mc_evolution": "vcirc"`. `ModelParametrization.knee_exponent(named, z)`
  returns gamma.
- **`fit_uvlf.py --dust b14epochs` now switches at z = 7**
  (`SwitchZBetaMUV.bouwens14_epochs(z_switch=7)`): Bouwens+14 below z = 7;
  from z = 7 the Bouwens+14 z = 7 slope (-0.20) through the EPOCHS Paper-1
  beta(M_UV = -19, z), with the Paper-1 sigma_beta(z). It stays the default
  `--dust`. The previous law (switch at z = 8, slope -0.15) is
  `--dust b14epochsz8`; `dust=b14epochs` folders from before 2026-12-16
  (without `_sigmaMin=`) used it, and their stored settings name it, so a
  resume under the new law is refused. The halogal default dust is
  unchanged.
- **Linear-in-(1+z) evolution of the joint fits** (`fit_uvlf.py
  --evolution linear`, opt-in; the default stays `--evolution powerlaw`):
  eps0, Mc and sigma_UV, when they
  evolve, are `A(z_p) + A_d1pz [(1 + z)/(1 + z_p) - 1]` (`<x>_0`,
  `<x>_d1pz`, flat `--d1pz-prior`, default U(-10, 10)), in log10 for eps0
  and Mc and in the value for sigma_UV; the scatter's mass slope is
  constant in z. `a` stays anchored at z_lo and z_hi and `b` given by
  b(z_lo) and b(z_hi)/b(z_lo) (`--slope-evolution linear` gives b the
  linear form). Folders get `_evo=linear` and the run settings
  `"evolution": "linear"`.
  `ModelParametrization`'s linear form is now `<x>_d1pz` (it was `<x>_dz`,
  linear in z, which no run used), linear in log10 for eps0 too
  (`parametrization.LINEAR_IN_LOG10`).
- **`ModelParametrization.is_physical(..., sigma_floor=0)`** rejects
  non-positive `a` and `b`, and accepts a non-positive sigma_UV line when
  the model has a scatter floor (the likelihood passes its `sigma_min`).

- **`LinearBetaMUV.bouwens14_slope_epochs_norm()`**: the Bouwens+14 z = 8
  beta-M_UV slope (-0.15) through the EPOCHS Paper-1 beta(M_UV = -19, z) fit,
  with the Paper-1 sigma_beta(z).
- **`SwitchZBetaMUV(low, high, z_switch)`**: one beta-M_UV relation below
  `z_switch` and another from it upwards. `SwitchZBetaMUV.bouwens14_epochs()`
  is Bouwens+14 at z < 8 and the relation above at z >= 8: `--dust b14epochs`
  in `examples/fit_uvlf.py`, now its default `--dust` (and what `--dust
  default` means); `bouwens14` stays the halogal package default.

- **`halogal.dust`**: a general dust prescription replacing the on/off
  `add_dust` switch. Models take `dust=<DustModel>` (or `dust=None` for no
  dust).
  - `BetaDust(beta_relation, dA_dbeta, beta_intr, scatter_average, z_max)`:
    per galaxy `A_UV = max(0, dA_dbeta * (beta - beta_intr))`, so galaxies
    bluer than the intrinsic slope are dust free instead of getting a
    negative attenuation. Defaults: Meurer+99 (`dA_dbeta = 1.99`,
    `beta_intr = -4.43/1.99`) with the Bouwens+14 beta-M_UV relation and
    `sigma_beta = 0.34`.
  - The scatter in beta enters through a closed-form average over the
    Gaussian beta distribution at fixed observed M_UV:
    `scatter_average="luminosity"` (default; `2.5 log10 <10**(0.4 A_UV)>`,
    which reduces to the old `+0.2 ln10 sigma^2 C1^2` term for red
    populations), `"mean"` (`<A_UV>`) or `"none"`.
  - beta-M_UV distributions: `LinearBetaMUV` (beta at a pivot M_UV, its slope
    and scatter, each any function of z; `from_linear_z`, `from_table`,
    `epochs_paper1()`), `Bouwens14BetaMUV` and the fully general
    `FunctionBetaMUV(mean_fn, sigma_fn)`.
  - Redshift-evolution helpers `ConstantZ`, `LinearZ` (with optional
    `z_clip`), `PowerLawZ`, `TabulatedZ` and `as_z_function`; `dA_dbeta` and
    `beta_intr` accept them too.
  - `config.EPOCHS_PAPER1_BETA_MUV`: EPOCHS Paper-1 fits of beta(M_UV=-19),
    dbeta/dM_UV and sigma_beta, each `A0 + A1 (z - 7)` over 6.5 < z < 13.5.
- `tests/conftest.py` (shared fixtures) and `tests/test_dust.py`.
- **Halo-mass-dependent scatter**: `sigma(Mh) = sigma + dsigma_dlogMh *
  (log10 Mh - 10.5)` (`BaseHODModel.scatter`), via the new HOD parameter
  `dsigma_UV_dlogMh` (`dsigma_Mstar_dlogMh` for `MstarHODModel`). The
  scatter parameter (e.g. `sigma_UV`) is then the scatter at the pivot
  `config.SIGMA_LOGMH_PIVOT` (log10 Mh = 10.5). The line is passed through a
  softplus, `w ln(1 + exp(L / w))` with `w = config.SIGMA_SOFTPLUS_WIDTH`
  (0.05), so the scatter tends smoothly to 0 instead of crossing it (no
  floor). The slope defaults to 0, which gives
  exactly the previous constant-scatter model.
  - `halogal.inference`: `dsigma_UV_dlogMh` joins `HOD_PARAM_SPEC` (linear
    coefficients `d_dsigmaUV_dlogMh_dz`, `C_dsigmaUV_dlogMh`, zero by
    default, as Shuntov+25 fit a constant scatter), so the slope can be
    sampled at fixed z or evolve with z in the `evolution` / `powerlaw`
    modes (`dsigma_UV_dlogMh_0`, `dsigma_UV_dlogMh_1`).
  - `examples/fit_uvlf.py --sigma-mh`: fits the slope too. With `--joint`,
    `sigma_UV` and its slope both evolve with z. Runs go in `..._sigmaMh`
    folders. Constant-scatter runs are unchanged and resume as before.
  - `ModelParametrization(..., sigma_anchors=True)` /
    `fit_uvlf.py --sigma-mh anchors`: the same line given instead by its
    values at two halo masses, `sigma_UV_Mlo` (10^9.5 Msun) and
    `sigma_UV_Mhi` (10^11.5 Msun; `config.SIGMA_ANCHOR_LOGMH`), each with
    the flat prior of `sigma_UV` and, with `--joint`, its own redshift
    evolution. They are converted to `sigma_UV` and `dsigma_UV_dlogMh`
    before the model is called. In `powerlaw` mode the anchors can share
    one exponent, `sigma_UV_1` (`sigma_UV_Mlo_0`, `sigma_UV_Mhi_0`,
    `sigma_UV_1`), so the whole sigma_UV(Mh) scales with z and keeps its
    shape; `fit_uvlf.py --joint --sigma-mh anchors` uses this
    (`--no-evolve sigma_UV` for no evolution). Runs go in
    `..._sigmaMh=anchors` folders.
  - `tests/test_scatter.py` rewritten for this API (the committed version
    targeted a callable `sigma_UV_linear` that was never implemented).
- `fit_uvlf.py --joint`: a free `logMc` now evolves by default through its
  values at the lowest and highest fitted redshift (`logMc_zlo`,
  `logMc_zhi`, each with the logMc prior), the same power law as `a`
  (`--Mc-evolution anchored`). `--Mc-evolution pivot` restores the earlier
  (`logMc_0`, `logMc_1`) form. The params-vs-z plot now quotes the right
  exponent for a mass given at two redshifts.
- **Linear z evolution of the scatter** (2026-12-16): `sigma_UV` of a
  mass-dependent scatter stays its value at 10^10.5 Msun
  (`config.SIGMA_LOGMH_PIVOT`; briefly 10 on 2026-12-16, which no run
  used). `ModelParametrization`
  has a linear form in `powerlaw` mode, `A(z) = A_0 + A_d1pz [(1 + z) /
  (1 + z_p) - 1]` (`<x>_0`, `<x>_d1pz`). `fit_uvlf.py --joint --sigma-mh
  slope` uses it by default (`--sigma-evolution linear`): `sigma_UV_0`
  (sigma_UV at 10^10.5 Msun, z_p), `sigma_UV_d1pz` ~ U(-10, 10) and a mass
  slope constant in z
  (`dsigma_UV_dlogMh_0`); `--sigma-evolution powerlaw` gives the earlier
  power laws. Folders get `_linear=sigma_UV`. The model-grid scripts now
  use `--sigma-mh slope` instead of `--sigma-mh anchors`.
- **Scatter floor** (2026-12-16): HOD models take `sigma_min`, default
  `config.SIGMA_MIN` = 0.3. The scatter tends smoothly to it instead of 0,
  `sigma(Mh) = s + w ln(1 + exp((L(Mh) - s) / w))` (w = 0.05), for a
  mass-dependent and a constant scatter alike; `sigma_min=0` gives the
  earlier behaviour. `fit_uvlf.py --sigma-min` (default 0.3) passes it to
  the model, records it as `sigma_min` in the run settings and adds
  `_sigmaMin=<s>` to the folder name; runs without the entry are rebuilt
  with no floor. The floor is also the lower bound of the flat prior on
  `sigma_UV` (and the `sigma_UV_Mlo` / `sigma_UV_Mhi` anchors):
  `Uniform(0.3, 10)` by default, `Uniform(1e-3, 10)` with `--sigma-min 0`;
  `--sigma-prior` overrides it. `tests/test_scatter_floor.py`.
- `ModelParametrization(..., pivots={"logMc": 7.0})`: a `powerlaw`-mode
  parameter of the (`<x>_0`, `<x>_1`) form can be normalised at a redshift
  of its own instead of `z_pivot` (`pivot_of(name)`).
- `fit_uvlf.py --joint` (2026-12-16): new default for `logMc`, and an
  option for `a`.
  - `--a-evolution anchored` (default, unchanged): `a` through `a_zlo` =
    a(z_lo) and `a_zhi` = a(z_hi). `--a-evolution pivot` gives the plain
    power law `a(z) = a_0 [(1+z)/(1+z_p)]^a_1`, with `a_1` sampled directly
    (EXPONENT_PRIOR).
  - `--Mc-evolution fixed` (default): `log10 Mc` is held at 11.8 at z = 7
    (`--Mc-fixed`; its own pivot whatever `--z-pivot`) and only the exponent
    `logMc_1` (EXPONENT_PRIOR) is sampled. Recorded as `z_pivot_logMc` in
    params.h5 and `pivots` in the run settings; folders get
    `_logMcz7=<value>`. With `--no-evolve logMc`, Mc is held at that value
    at every z (`logMc_1` = 0) instead of being a free constant.
    `--Mc-evolution anchored` restores the previous default (and `anchored`
    or `pivot` the free constant Mc with `--no-evolve logMc`).
- `fit_uvlf.py`: the default prior on `logMc` is now Gaussian,
  `Normal(11.5, 0.5)` (on each of `logMc_zlo`, `logMc_zhi` in joint fits).
  `--logMc-prior LO HI` gives a flat prior instead (`8 14` for the earlier
  default).
- `examples/shell_scripts/run_joint_dynesty_models.sh`: runs 43 joint dynesty fits
  (evolving or constant eps0, Mc, a, b and sigma_UV forms) in the container.
- `satellites=False` on the HOD models (`UVHODModel`, `MstarHODModel` and
  the FFB variants): `N_sat = 0`, so the abundance, bias and halomod
  clustering are those of centrals only. It is a model parameter (in
  `param_names()`, `update_parameters`, the caches and the halomod wrapper).
- `examples/fit_uvlf.py --satellites / --no-satellites`: fits are now
  centrals only by default. `logMcut`, `logMsat` and `asat` are then dropped
  from the fit (and cannot be given to `--fix` / `--free`); such runs go in
  `..._nosat` folders and record `"satellites": false` in the run settings.
  `--satellites` restores the previous behaviour (satellite HOD fixed at
  Shuntov+25 unless freed), with the same folder names and settings as
  before.
- `GaussianLikelihood(model_kwargs=...)`: fixed settings passed to every
  bin's `HODModel`, e.g. `model_kwargs={"dust": BetaDust(...)}` to fit with a
  different dust prescription.
- `examples/fit_uvlf.py`:
  - `--dust {bouwens14,epochs,none}` chooses the dust prescription
    (`bouwens14`, the halogal default, is also accepted as `default`). The choice
    is in the output folder name (`..._dust=<choice>`), and the full dust
    model is stored in the chain's run settings, so a chain is never
    resumed or re-plotted with different dust. Folders without `_dust=`
    predate the option and used the earlier, unclipped dust formula.
  - `auv_mhalo.pdf`: A_UV(Mh) of the mean central (posterior median and
    16-84%, the reference curve and the fitted halo-mass range), made for
    every fit with dust, single-z and per bin of a joint fit.

- **`halogal.inference`**: Bayesian fitting of the UVHMR/HOD model to UV
  luminosity functions, angular/projected clustering and number densities.
  - `Parameter`, `ParameterSet` and the `Uniform`, `Normal`, `LogUniform`
    priors; any parameter can be free or fixed.
  - `ModelParametrization` with two regimes: `fixed_z` (HOD parameters at one
    redshift) and `evolution` (linear redshift-evolution coefficients fitted
    jointly across bins).
  - `Dataset.uvlf`, `Dataset.clustering`, `Dataset.number_density`, each with a
    full covariance or diagonal errors.
  - `GaussianLikelihood`, which keeps one `halomod` model per redshift bin and
    only updates it while sampling; `check()` validates a setup before a run.
  - `EmceeSampler` and `DynestySampler` behind one interface. Both take
    `processes=N` and build the model once per worker.
  - `EmceeSampler.run`: HDF5 checkpoint/resume (`backend=`) and
    autocorrelation-based stopping (`convergence=True`).
  - `EmceeSampler.run(callback=..., callback_every=100)`: calls
    `callback(sampler)` every N steps in both modes, e.g. for progress plots
    during a long run.
  - `InferenceResult`: summaries, weighted quantiles, corner plot, evidence,
    `save()` / `load()`.
  - `Dataset.uvlf(sigma_low=..., sigma_upp=...)`: asymmetric errors through a
    split-normal likelihood. Each point uses its lower error when the model
    lies below it and its upper error otherwise. The normalisation is model
    independent, so the likelihood is continuous where the model crosses a
    point. `Dataset.effective_sigma(model)` returns the errors in use.
  - `Dataset.uvlf(dMUV=...)`: the bin width (scalar or per point). The model
    is then averaged over each data bin, as a binned UVLF measures. The default
    is unchanged: the 0.05 mag width, effectively Phi at the bin centre.
- HOD occupation functions cache the selection variable (M_UV(Mh) with its
  iterative dust correction, or log Mstar(Mh)). It is recomputed only when a
  parameter, setting or the halo-mass grid changes, not for every threshold:
  a UVLF likelihood call is ~5x faster, with identical results.
- The EPOCHS-v2 (Austin et al. 2026, EPOCHS-DR2) UVLF at z = 7-12.5, in
  `examples/austin26_data/` with the loader `examples/austin26_data.py`.
- `examples/fit_uvlf.py`: a single-redshift fit of the EPOCHS-v2 UVLF with
  `eps0`, `a` and `sigma_UV` free. `logMc`, the high-mass slope `b` and the
  satellite HOD are fixed to the Shuntov+2025 evolution at that redshift. It
  writes a corner plot, a data + model + residuals plot and a convergence
  diagnostic to `examples/outputs/` (git-ignored). Convergence is logged to a
  text file at every check. The fit and plots are written when the run
  finishes, or from the saved chain when it is stopped with Ctrl-C or SIGTERM.
  The checkpoint stores the settings defining the posterior, and a resume
  with different settings is refused (with `--outdir`). `--nsteps` caps the total number of
  steps including resumed ones. `--fix NAME` fixes any parameter at its
  Shuntov+25 value, `--fix NAME=VALUE` at an explicit value, and `--free NAME`
  fits one that is fixed by default. `--shuntov z7.3` (or `z4.3`, `z5.4`)
  takes the Shuntov+25 values from that bin's Table 2 posterior medians
  instead of their redshift evolution (`--shuntov evo`, the default). Outputs go to
  `EPOCHS_DR2_UVLF/fixed=<p1>+<p2>+..._shuntov25_<shuntov>[_n]/z=<z>/` (e.g. `..._shuntov25_z7.3`). Each run saves its fixed values
  and priors to `params.h5`, and a re-run uses the first `_n`
  folder whose records match, or starts a new one. `--init prior` (default) starts
  new chains from draws from the priors; `--init fiducial` starts them in a
  Gaussian ball about the Shuntov+25 values (`--init-scatter`). The
  starting positions are saved in `params.h5` (group `walker_start`). The fitted data
  points are saved in `params.h5` (group `data`). A run with different
  fitted data or settings (M_UV cut, HMF grid, walkers) for the same z goes
  to a new `z=<z>_2`, `_3`, ... folder. Every fit discards burn-in and thins as
  galfind does: tau is the largest autocorrelation time (N/50 if emcee
  cannot yet estimate it), and the first 2 tau steps are dropped and the rest
  thinned by tau/2. The corner plot reports N_walkers, N_steps and
  N_steps/(50 tau_max). eps0 is shown as log10 in the corner
  plot and the walker traces (it is still sampled linearly). `--z` takes
  several bins (or `all`) and fits them in turn; an interrupt writes the
  current bin's fit and plots, skips the rest and exits with status 130. Walkers
  move with emcee's differential-evolution proposals by default (`--moves de`;
  `--moves stretch` for the stretch move). The plots of an already converged chain
  are not remade if they exist (`--replot` forces them). The UVLF plot lists the fixed values in the
  main panel and shows log10(Phi_obs/Phi_model) with the reduced chi^2 and
  p-value below it. Each fit also plots the star-formation efficiency
  eps(Mh) (`sfe_mhalo.pdf`), the mean M_UV(Mh) with its sigma_UV scatter
  (`muv_mhalo.pdf`) and the galaxy bias in M_UV bins and of cumulative
  M_UV < M_UV,thresh samples, against Shuntov+25's published values
  (`galaxy_bias.pdf`), all with posterior 16-84% bands from the same draws as
  the UVLF band. Re-running on a converged chain adds any of them that are
  missing.
- `ModelParametrization("powerlaw", z_pivot=...)`: power-law redshift
  evolution `A(z) = A_0 ((1 + z)/(1 + z_pivot))**A_1`, with coefficients
  `<x>_0` (value at the pivot) and `<x>_1` (exponent) per HOD parameter
  (`powerlaw_param_names()`); for masses `log10 M` is linear in
  `log10(1 + z)`. A parameter without power-law coefficients follows the
  linear law (`d_<x>_dz`, `C_<x>`; by default the published Shuntov+25
  evolution).
- `examples/fit_uvlf.py --joint`: fits several EPOCHS-v2 bins at once with
  each free parameter evolving as a power law normalised at `--z-pivot`
  (default 7). `--no-evolve NAME` keeps a free parameter constant in z.
  Fixed parameters follow Shuntov+25. Outputs go to
  `EPOCHS_DR2_UVLF/joint_powerlaw/`, with a parameters-vs-z plot, a plot
  overlaying every bin (`combined_z.pdf`: UVLF with data, SFE, M_UV-Mhalo
  and bias, coloured by z) and the single-z plots of every bin. `--joint` with a single bin runs the ordinary single-z fit.
- `examples/fit_uvlf.py --lit [NAME ...]`: also fits literature UVLFs, by
  default the bright-end Bowler+17, Varadaraj+23 and Varadaraj+26 points at
  z=7 (copied from flags_data into `examples/literature_data/`, loader
  `examples/literature_data.py`). Each set is fitted with its own bin widths,
  shown in the UVLF plot with its residuals, saved in `params.h5` and gets
  outputs go to a folder named after the fitted data, e.g.
  `EPOCHS_DR2+Bowler17+Varadaraj23+Varadaraj26_UVLF/` instead of
  `EPOCHS_DR2_UVLF/`.
- Parallel emcee pool workers ignore SIGINT, so Ctrl-C stops a
  `processes=N` run cleanly from the main process.
- `halogal.crosscorr`: `Selection` and `CrossCorrelation` for cross-correlations
  between two magnitude-selected samples.
- `environment.yml` with a known-good conda-forge stack, and the
  `halogal[inference]` extra.

### Fixed

- Cosmology is defined once (`config.DEFAULT_COSMO_PARAMS`) and passed to
  `halomod` as well as Colossus; previously the clustering ran with `halomod`'s
  own `sigma8`/`ns`/transfer function while the UVLF used halogal's.
- The `halomod` halo mass function is converted to `dn/dlog10M` like the
  Colossus one; absolute quantities on that path were low by `1/ln(10)`.
- `h` in the unit conversions follows the active cosmology instead of a
  hard-coded 0.7.
- Integer magnitude or mass arrays no longer truncate the UVLF / `N_sat`.
- Misspelled parameter names passed to `Observables` methods raise `TypeError`
  instead of being ignored.
- Magnitude-binned clustering samples (`MUV_thresh2`) are handled correctly
  and mis-ordered thresholds are rejected.
- Two typos in the Bouwens+2021 UVLF errors shipped in
  `examples/bouwens21_data.py` (z~5 and z~6, a factor of 10 too small).

### Changed

- **The EPOCHS-v2 UVLF data (`examples/austin26_data/UVLF_EPOCHS-DR2.ecsv`)
  is now the `compl_UV_SNR_by_eye_removed` scenario**: completeness
  corrected in (z, rest-UV SNR) and the galaxies flagged by eye removed,
  with the fiducial sample at z = 7-10 and the gold sample at z = 11 and
  12.5 (47 points, was 53). The table gains `Ngals` and `sample` columns,
  and is written by `EPOCHS-v2/Paper-2/uvlf_scenario_to_uvlf_hod.py`. Fits
  of the old data are not resumed: the changed data hash sends new runs to
  a `z=<z>_2` (etc.) folder.

- Default dust is clipped per galaxy before averaging over the beta scatter,
  so faint galaxies whose mean beta is near or below `beta_intr` get slightly
  more attenuation than before (e.g. ~0.08 -> ~0.28 mag at M_UV = -16,
  z = 6). Bright galaxies are unchanged.
- `UVHMRModel.param_names()` lists `dust` instead of `add_dust`.
- `examples/fit_uvlf.py`: the default `--nsteps` cap is 100000 steps per
  walker (was 50000).

- Requires Python >= 3.9 and `numpy < 2` (a `camb` limitation).
- Only the `halogal` package is installed; the top-level `tests` and `examples`
  directories are no longer shipped as packages.
- `tests/test_core.py`, which targeted a module that no longer exists, is
  replaced by `tests/test_model.py`.

### Deprecated

- `add_dust=` (models, `MUV_from_SFR`) and `remove_dust=` (`SFR_from_MUV`)
  are still accepted with a `DeprecationWarning`: `True` maps to the default
  dust model and `False` to no dust. The `add_dust` model attribute is now a
  view of `dust`; setting it warns.

## 0.1.0

Initial release: UV-halo mass relation, HOD, UV luminosity function, galaxy
bias and `halomod` correlation functions.
