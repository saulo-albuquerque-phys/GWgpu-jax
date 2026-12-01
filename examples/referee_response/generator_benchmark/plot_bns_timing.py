#!/usr/bin/env python
"""Fig. 7 (Sec. III.2.B) at the stated grid: serial single-core CPU evaluation time of mlgw-bns and mlgw-bns-jax,
4 s at 2048 Hz (20-1024 Hz, 4017 frequencies), 2000 waveforms each.

Inputs: bns_baseline_1thread.4s_2048Hz_20-1024Hz.npz (bench_bns_baseline.py, Python 3.9: mlgw-bns 0.12.1 and
mlgw-bns-jax on jax 0.4.30, same process) and bns_jax_py311_jax0431_1thread.npy (mlgw-bns-jax alone on
Python 3.11, jax 0.4.31: mlgw-bns does not install on Python >= 3.11).

    python plot_bns_timing.py --out exec_time_cdf_4s_2048Hz.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE / "exec_time_cdf_4s_2048Hz.png"))
a = ap.parse_args()

d = np.load(HERE / "bns_baseline_1thread.4s_2048Hz_20-1024Hz.npz")
sets = [(d["orig"], "tab:blue", "-", r"\texttt{mlgw-bns} (Python 3.9)"),
        (d["jax"], "tab:green", "-", r"\texttt{mlgw-bns-jax}, \texttt{jax} 0.4.30 (Python 3.9)"),
        (np.load(HERE / "bns_jax_py311_jax0431_1thread.npy"), "tab:green", "--",
         r"\texttt{mlgw-bns-jax}, \texttt{jax} 0.4.31 (Python 3.11)")]
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 15})
fig, ax = plt.subplots(figsize=(8.6, 5.2))
for t, c, ls, lab in sets:
    x = np.sort(np.log10(t))
    ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", lw=1.8, color=c, ls=ls, label=lab)
    ax.axvline(np.log10(np.median(t)), ls=":", color=c, lw=1.3)
    print(f"{lab:60s} median {1e3 * np.median(t):.2f} ms")
ax.set_xlim(-2.75, -2.0)
ax.set_xlabel(r"$\log_{10}$[ Evaluation time [s] ]")
ax.set_ylabel("Cumulative distribution")
ax.legend(loc="center right", fontsize=12)
ax.grid(alpha=0.15)
fig.tight_layout()
fig.savefig(a.out, dpi=180)
print("wrote", a.out)
