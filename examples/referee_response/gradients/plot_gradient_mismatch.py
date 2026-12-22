#!/usr/bin/env python
"""Plot the AD-vs-FD gradient mismatch of the surrogates (gradient_mismatch_scan.py) averaged in bins
of each intrinsic parameter over its training range. The average is the geometric mean (mean of
log10 MM): a few points where the finite differences themselves are noisy (MM growing as step^-2
for the mass derivatives, e.g. the BBH point M = 118.6, q = 0.84) would otherwise dominate a bin.

    python plot_gradient_mismatch.py --bbh gradient_mismatch_bbh.npz --bns gradient_mismatch_bns.npz \
        --out gradient_mismatch_vs_params.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bbh", default="gradient_mismatch_bbh.npz")
ap.add_argument("--bns", default="gradient_mismatch_bns.npz")
ap.add_argument("--bins", type=int, default=10)
ap.add_argument("--out", default="gradient_mismatch_vs_params.pdf")
a = ap.parse_args()

plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "legend.fontsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "mathtext.fontset": "cm"})
DERIV = {"m1": r"$\partial_{m_1}$", "m2": r"$\partial_{m_2}$", "chi1": r"$\partial_{\chi_{1z}}$",
         "chi2": r"$\partial_{\chi_{2z}}$", "lambda1": r"$\partial_{\Lambda_1}$", "lambda2": r"$\partial_{\Lambda_2}$"}
COLOR = {"m1": "#1f77b4", "m2": "#17becf", "chi1": "#d62728", "chi2": "#ff7f0e", "lambda1": "#2ca02c", "lambda2": "#9467bd"}
XLAB = {"M": r"$M\ [M_\odot]$", "q": r"$q$", "chi1": r"$\chi_{1z}$", "chi2": r"$\chi_{2z}$",
        "lambda1": r"$\Lambda_1$", "lambda2": r"$\Lambda_2$"}
ROWS = [("bbh", a.bbh, ["M", "q", "chi1", "chi2"], r"\texttt{mlgw-jax}"),
        ("bns", a.bns, ["M", "q", "chi1", "chi2", "lambda1", "lambda2"], r"\texttt{mlgw-bns-jax}")]
ncol = max(len(r[2]) for r in ROWS)
fig, axes = plt.subplots(2, ncol, figsize=(2.4 * ncol, 6.2), sharey="row")
for row, (case, path, coords, label) in enumerate(ROWS):
    D = np.load(path); MM = D["MM"]; names = [str(n) for n in D["names"]]
    ok = np.all(np.isfinite(MM), 1)
    print(f"{case}: {ok.sum()} points; median MM " + ", ".join(f"{n} {np.median(MM[ok, j]):.1e}" for j, n in enumerate(names))
          + "; max " + ", ".join(f"{n} {np.max(MM[ok, j]):.1e}" for j, n in enumerate(names)))
    for c, cname in enumerate(coords):
        ax = axes[row, c]
        x = D[cname][ok]
        edges = np.linspace(x.min(), x.max(), a.bins + 1); mid = 0.5 * (edges[1:] + edges[:-1])
        ib = np.clip(np.digitize(x, edges) - 1, 0, a.bins - 1)
        for j, n in enumerate(names):
            y = np.array([10 ** np.log10(MM[ok, j][ib == b]).mean() if np.any(ib == b) else np.nan for b in range(a.bins)])
            ax.plot(mid, y, "o-", ms=3, lw=1.3, color=COLOR[n], label=DERIV[n])
        ax.set_yscale("log"); ax.set_xlabel(XLAB[cname]); ax.grid(alpha=0.3, which="major")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        if c == 0:
            ax.set_ylabel("gradient mismatch\n(geometric mean)")
            ax.text(0.04, 0.93, label.replace(r"\texttt{", "").replace("}", ""), transform=ax.transAxes,
                    fontsize=14, va="top", family="monospace")
    for c in range(len(coords), ncol):
        axes[row, c].axis("off")
fig.tight_layout()
hs, ls_ = axes[1, 0].get_legend_handles_labels()                     # BNS row has all six derivatives
axes[0, ncol - 1].legend(hs, ls_, loc="center", frameon=False, ncol=2, title="derivative")
fig.savefig(a.out, bbox_inches="tight")
fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", a.out)
