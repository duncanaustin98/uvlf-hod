"""sigma_UV against log10 Mh for a finished joint fit with mass-dependent scatter
(--sigma-mh slope or anchors): posterior median and 16-84% band at each fitted
z, the scatter evaluated exactly as the model uses it (linear law in log10 Mh,
softplus-ed onto its floor). The top axis of each panel gives the median-model
mean M_UV(Mh) at that z, so the halo masses the UVLF actually constrains can
be read off.

Usage:
    python plot_sigma_uv_mh.py <fit output folder> [--draws N] [--out PATH]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_uvlf import DUST_CHOICES, dust_model  # noqa: E402
from halogal.config import SIGMA_ANCHOR_LOGMH, SIGMA_LOGMH_PIVOT  # noqa: E402
from halogal.inference.parametrization import ModelParametrization  # noqa: E402
from halogal.model import UVHODModel  # noqa: E402

MUV_FAINT = -18.0   # faint limit of the fitted UVLF bins (settings muv_max)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    state = json.loads((a.folder / "nested_state.json").read_text())
    s = state["settings"]
    if not s.get("sigma_mh"):
        sys.exit("this fit has no mass-dependent sigma_UV (--sigma-mh)")
    anchors = s["sigma_mh"].get("parametrization") == "anchors"
    duty = s.get("sigma_evolution") == "duty"
    zs = s["z"]
    match = [n for n in DUST_CHOICES if repr(dust_model(n)) == s["dust"]]
    if not match:
        sys.exit("no --dust preset matches the fit's dust model")
    dust = dust_model(match[0])
    # scatter floor of the fit: recorded when non-zero; runs without it had
    # none (halogal's default is now 0.3)
    sigma_min = float(s.get("sigma_min", 0.0))

    post = np.load(a.folder / "posterior.npz")
    names = [str(n) for n in post["names"]]
    samples = post["samples"]      # equal-weight
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(samples), size=min(a.draws, len(samples)),
                     replace=False)
    named = [dict(zip(names, row)) for row in samples[idx]]
    med_named = dict(zip(names, np.median(samples, axis=0)))

    # fixed parameters (e.g. logMc_0 with --Mc-evolution fixed) and any
    # parameter normalised at a redshift of its own (settings "pivots")
    fixed = {k: float(v) for k, v in s.get("fixed", {}).items()}
    named = [{**fixed, **p} for p in named]
    med_named = {**fixed, **med_named}
    par = ModelParametrization("powerlaw", z_pivot=s["z_pivot"],
                               z_lo=min(zs), z_hi=max(zs),
                               sigma_anchors=anchors,
                               pivots=s.get("pivots"),
                               knee_vcirc=s.get("Mc_evolution") == "vcirc",
                               sigma_vcirc=s.get("sigma_evolution") == "vcirc",
                               sigma_duty=duty)

    logmh = np.linspace(8.5, 13.0, 181)
    Mh = 10 ** logmh

    def sigma_curve(p, z):
        m = UVHODModel(z, **par.params_for_redshift(p, z), dust=dust, sigma_min=sigma_min)
        return np.broadcast_to(m.scatter(Mh), Mh.shape)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True,
                             sharey=True)
    ymax = 0
    for ax, z in zip(axes.flat, zs):
        curves = np.array([sigma_curve(p, z) for p in named])
        lo, med, hi = np.percentile(curves, [16, 50, 84], axis=0)
        lo2, hi2 = np.percentile(curves, [2.5, 97.5], axis=0)
        ymax = max(ymax, hi2[(logmh >= 9) & (logmh <= 12.5)].max())
        ax.fill_between(logmh, lo2, hi2, color="tab:blue", alpha=0.15, lw=0,
                        label="2.5-97.5%")
        ax.fill_between(logmh, lo, hi, color="tab:blue", alpha=0.35, lw=0,
                        label="16-84%")
        ax.plot(logmh, med, color="tab:blue", lw=2,
                label="median of $\\sigma_{UV}(M_h)$")
        for m in (SIGMA_ANCHOR_LOGMH if anchors else (SIGMA_LOGMH_PIVOT,)):
            ax.axvline(m, color="0.5", ls=":", lw=1)

        # median-model M_UV(Mh): mark the faint limit of the fitted data and
        # put M_UV on the top axis
        mmed = UVHODModel(z, **par.params_for_redshift(med_named, z),
                          dust=dust, sigma_min=sigma_min)
        muv = np.asarray(mmed.MUV(Mh), dtype=float)
        ok = np.isfinite(muv)
        order = np.argsort(muv[ok])
        lm_ok, mu_ok = logmh[ok], muv[ok]
        if mu_ok.min() < MUV_FAINT < mu_ok.max():
            lm_faint = np.interp(MUV_FAINT, mu_ok[order], lm_ok[order])
            ax.axvspan(logmh[0], lm_faint, color="0.9", zorder=0,
                       label=rf"$M_{{UV}} > {MUV_FAINT:g}$ (no data)")

        def f_mu(x, lm=lm_ok, mu=mu_ok):
            return np.interp(x, lm, mu)

        def f_lm(y, lm=lm_ok, mu=mu_ok, o=order):
            return np.interp(y, mu[o], lm[o])

        sec = ax.secondary_xaxis("top", functions=(f_mu, f_lm))
        sec.set_xlabel(r"median $\langle M_{UV}\rangle(M_h)$", fontsize=9)
        sec.tick_params(labelsize=8)
        lo_mu, hi_mu = sorted(f_mu(np.array([logmh[0], logmh[-1]])))
        sec.set_xticks([m for m in range(-28, -7, 2)
                        if lo_mu + 0.5 < m < hi_mu - 0.5])
        ax.text(0.04, 0.93, rf"$z = {z:g}$", transform=ax.transAxes,
                fontsize=12, va="top",
                bbox=dict(fc="white", ec="none", alpha=0.8))

    for ax in axes[-1]:
        ax.set_xlabel(r"$\log_{10}(M_h / M_\odot)$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\sigma_{UV}$ [mag]")
    axes[0, 0].set_ylim(0, 1.05 * ymax)
    axes[0, 0].set_xlim(logmh[0], logmh[-1])
    axes[0, 0].set_xticks(np.arange(9, 14))
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(
        r"$\sigma_{UV}(M_h, z)$: joint dynesty fit, "
        + (r"from the mass loading and $f_{\rm duty}$; " if duty else
           r"linear in $\log M_h$ "
           rf"through $10^{{{SIGMA_ANCHOR_LOGMH[0]}}}$ and "
           rf"$10^{{{SIGMA_ANCHOR_LOGMH[1]}}}\,M_\odot$ (dotted), "
           r"power law in $(1+z)$; " if anchors else
           r"linear in $\log M_h$ "
           rf"about $10^{{{SIGMA_LOGMH_PIVOT:g}}}\,M_\odot$ (dotted); ")
        + 
        rf"$\ln Z = {state['logz']:.1f}$", fontsize=11)
    fig.tight_layout()
    out = a.out or a.folder / "sigma_uv_mhalo.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"Saved {out} (+ .png)")

    # anchor summary
    for z in zs:
        rows = [par.params_for_redshift(p, z) for p in named]
        for m in SIGMA_ANCHOR_LOGMH:
            v = [UVHODModel(z, **r, dust=dust, sigma_min=sigma_min).scatter(10 ** m) for r in rows]
            q = np.percentile(v, [16, 50, 84])
            print(f"z={z:<5g} logMh={m}: sigma_UV = {q[1]:.3f} "
                  f"+{q[2]-q[1]:.3f} -{q[1]-q[0]:.3f}")


if __name__ == "__main__":
    main()
