#!/usr/bin/env python
"""Gradient mismatch between automatic differentiation and finite differences of the surrogates,
across the training ranges of their intrinsic parameters.

For each random point and each intrinsic parameter theta_i we compare the derivative of h+ computed
with jax.jacfwd (AD) with a central finite difference of the same surrogate (FD), through the
noise-weighted inner product used in the gradient tests of the paper:

    MM_i = 1 - <dh_AD/dtheta_i | dh_FD/dtheta_i> / (||dh_AD/dtheta_i|| ||dh_FD/dtheta_i||)

  bbh: mlgw-jax (SEOBNRv5HM surrogate, (2,2) mode), 8 s at 4096 Hz with t = 0 at the peak,
       GW150914 H1 PSD, 20-1024 Hz; M ~ U[40, 150] Msun, q ~ U[0.1, 1], chi_i ~ U[-0.9, 0.9];
       derivatives w.r.t. (m1, m2, chi1, chi2); FD steps 1e-3 (absolute), as in gen_seob_fd_stencil.py
  bns: mlgw-bns-jax (TEOBResumSPA surrogate), GW170817 frequencies (23-1500 Hz, df = 1/128 Hz),
       GWTC-1 H1 PSD; M ~ U[2.4, 3.1], q ~ U[0.5, 1], chi_i ~ U[-0.5, 0.5], Lambda_i ~ U[5, 5000];
       derivatives w.r.t. (m1, m2, chi1, chi2, Lambda1, Lambda2); FD steps as the middle steps of
       gen_teob_fd_stencil.py (3e-6 relative for masses, 3e-5 absolute for spins, 3e-3 relative for Lambda)

    python gradient_mismatch_scan.py bbh --n 1000 --out gradient_mismatch_bbh.npz
    python gradient_mismatch_scan.py bns --n 1000 --out gradient_mismatch_bns.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("case", choices=["bbh", "bns"])
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

rng = np.random.default_rng(a.seed)

if a.case == "bbh":
    from gwgpu_jax.mlgw_jax.mlgw_bbh_jax_waveform_generator import MLGWBBHGenerator
    srate, T, t_end = 4096.0, 8.0, 0.12
    t_grid = np.arange(-T + t_end, t_end, 1.0 / srate)
    N = t_grid.size; dt = 1.0 / srate
    f = np.fft.rfftfreq(N, dt); band = (f >= 20.0) & (f <= 1024.0); fb = f[band]
    psd_dir = HERE.parent / "gw150914_mlgw_bbh/data_lvk_welch"
    meta = json.load(open(psd_dir / "metadata.json"))
    f_psd = np.arange(int(meta["duration"] * meta["sampling_frequency"]) // 2 + 1) / meta["duration"]
    psd = np.interp(fb, f_psd, np.load(psd_dir / "H1_psd.npy"))
    w = 4.0 * (f[1] - f[0]) / psd
    x = np.linspace(0, 1, N); W = np.ones(N); al, ar = 0.2, 0.001          # same taper as the PE runs
    l, r = x < al / 2, x > 1 - ar / 2
    W[l] = 0.5 * (1 + np.cos(2 * np.pi * (x[l] / al - 0.5))); W[r] = 0.5 * (1 + np.cos(2 * np.pi * ((x[r] - 1) / ar + 0.5)))
    gen = MLGWBBHGenerator(model=4).generate
    Wj, Tj, bj = jnp.asarray(W), jnp.asarray(t_grid), jnp.asarray(np.where(band)[0])

    def sur(th):
        hp, _ = gen(jnp.concatenate([th, jnp.array([400.0, 0.6, 0.0])]), Tj, modes=(2, 2))
        return (jnp.fft.rfft(hp * Wj) * dt)[bj]

    NAMES = ["m1", "m2", "chi1", "chi2"]
    M = rng.uniform(40, 150, a.n); q = rng.uniform(0.1, 1.0, a.n)
    c1, c2 = rng.uniform(-0.9, 0.9, a.n), rng.uniform(-0.9, 0.9, a.n)
    m1 = M / (1 + q); m2 = q * m1
    PTS = np.stack([m1, m2, c1, c2], 1)
    COORDS = dict(M=M, q=q, chi1=c1, chi2=c2)
    step = lambda th, j: 1e-3
else:
    from gwgpu_jax.mlgw_jax.mlgw_bns_jax_waveform_generator import MLGWBNSGenerator
    S = np.load(HERE / "teob_stencil.npz")
    fb = S["freqs"]
    data = HERE.parent / "gw170817_mlgw_bns/data_gwtc1"
    meta = json.load(open(data / "metadata.json"))
    f_full = np.arange(int(meta["duration"] * meta["sampling_frequency"]) // 2 + 1) / meta["duration"]
    idx = np.searchsorted(f_full, fb)
    w = 4.0 * (fb[1] - fb[0]) / np.load(data / "H1_psd.npy")[idx]
    predict = MLGWBNSGenerator().predict
    fj = jnp.asarray(fb)

    def sur(th):
        m1, m2, c1, c2, l1, l2 = (th[i] for i in range(6))
        hp, _ = predict(jnp.stack([m1 / m2, l1, l2, c1, c2]), fj, total_mass=m1 + m2, distance_mpc=40.0, inclination=2.5)
        return hp

    NAMES = ["m1", "m2", "chi1", "chi2", "lambda1", "lambda2"]
    M = rng.uniform(2.4, 3.1, a.n); q = rng.uniform(0.5, 1.0, a.n)
    c1, c2 = rng.uniform(-0.5, 0.5, a.n), rng.uniform(-0.5, 0.5, a.n)
    l1, l2 = rng.uniform(5, 5000, a.n), rng.uniform(5, 5000, a.n)
    m1 = M / (1 + q); m2 = q * m1
    PTS = np.stack([m1, m2, c1, c2, l1, l2], 1)
    COORDS = dict(M=M, q=q, chi1=c1, chi2=c2, lambda1=l1, lambda2=l2)
    step = lambda th, j: (3e-5 if j in (2, 3) else (3e-6 if j < 2 else 3e-3) * th[j])

ip = lambda x, y: float(np.real(np.sum(x * np.conj(y) * w)))
sur_j, sur_jac = jax.jit(sur), jax.jit(jax.jacfwd(sur))

MM = np.full((a.n, len(NAMES)), np.nan)
t0 = time.time()
for k, th in enumerate(PTS):
    J = np.asarray(sur_jac(jnp.asarray(th)))
    for j in range(len(NAMES)):
        h = step(th, j); e = np.zeros(len(NAMES)); e[j] = h
        D = (np.asarray(sur_j(jnp.asarray(th + e))) - np.asarray(sur_j(jnp.asarray(th - e)))) / (2 * h)
        MM[k, j] = 1.0 - ip(J[:, j], D) / np.sqrt(ip(J[:, j], J[:, j]) * ip(D, D))
    if k % 50 == 0:
        print(f"{k}/{a.n}  {time.time() - t0:.0f}s  median MM so far: "
              + ", ".join(f"{nm} {np.nanmedian(MM[:k + 1, j]):.1e}" for j, nm in enumerate(NAMES)), flush=True)
np.savez(a.out, MM=MM, names=np.array(NAMES), points=PTS, **COORDS)
print("saved", a.out)
