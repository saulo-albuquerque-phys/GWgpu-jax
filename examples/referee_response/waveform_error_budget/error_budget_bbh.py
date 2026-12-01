#!/usr/bin/env python
"""Step 2 of the mlgw-jax error budget (repo venv with tensorflow + tf2jax): where does the surrogate's error
come from, and which modes dominate it (referee 1, comment 2)?

Input: SEOBNRv5HM test waveforms in the training representation (gen_seob_test_set.py). For every mode and
test point we build, on the model time grid,
  T  the target (SEOBNRv5HM),
  P  its projection onto the surrogate's PCA basis (K = 4 amplitude, 6 phase components; float64),
  N  the network prediction of the PCA coefficients, reconstructed in float64,
  S  the mode as shipped (mode_generator.get_raw_mode, i.e. N with float32 reconstruction),
and compare them in the time domain on a uniform grid (4096 Hz at M = 20 Msun, the full 2 s/Msun span),
with a flat noise spectrum as in Sec. III, maximised over a constant phase:
  grid        native SEOBNRv5HM vs T (from step 1): interpolation onto the 2000-point model grid
  pca         T vs P: truncation of the PCA basis
  regression  P vs N: error of the neural networks
  total       T vs N (and T vs S)
The PCA truncation is also evaluated with fewer components (amplitude and phase separately), and the
regression error is split into amplitude and phase parts. Finally the orientation-averaged share of each
mode in the total error energy, sum_lm ||h_lm^T - h_lm^N||^2 (fixed phase convention, the one the model
uses), tells whether the error of the full waveform is dominated by the subdominant modes.

    venv/bin/python error_budget_bbh.py --test-set seob_test_set.npz --out error_budget_bbh.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--test-set", default=str(HERE / "seob_test_set.npz"))
ap.add_argument("--out", default=str(HERE / "error_budget_bbh.json"))
ap.add_argument("--srate", type=float, default=4096.0)
a = ap.parse_args()

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(REPO / "gwgpu_jax/mlgw_jax/mlgw_bbh_jax"))
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from mlgw.GW_generator import GW_generator
    gen = GW_generator(4)

D = np.load(a.test_set)
TH, GRID, MODES = D["theta"], D["grid"], [tuple(m) for m in D["modes"]]
M = float(D["m_tot"])
tu = np.arange(GRID[0] * M, GRID[-1] * M, 1.0 / a.srate) / M
nu = TH[:, 0] / (1 + TH[:, 0]) ** 2


def on_u(A, P):
    return np.interp(tu, GRID, A) * np.exp(1j * np.interp(tu, GRID, P))


def mm(x, y, maxphase=True):
    z = np.vdot(x, y)
    ov = np.abs(z) if maxphase else z.real
    return float(1.0 - ov / np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real))


res = {"n_points": int(len(TH)), "m_tot": M, "modes": {}, "settings": dict(
    q_range=[1, 10], chi_range=[-0.9, 0.9], flat_psd=True, span_s_per_Msun=[float(GRID[0]), float(GRID[-1])],
    srate=a.srate, metric="1 - |<a,b>|/(|a||b|), time domain, flat noise, maximised over a constant phase")}
err_energy = np.zeros((len(TH), len(MODES)))
sig_energy = np.zeros((len(TH), len(MODES)))
for j, lm in enumerate(MODES):
    mg = gen.modes[gen.mode_dict[lm]]
    TA, TP = D["amp"][:, j, :], D["ph"][:, j, :]
    Ka, Kp = mg.amp_PCA.get_dimensions()[1], mg.ph_PCA.get_dimensions()[1]
    ra, rp = mg.amp_PCA.reduce_data(TA), mg.ph_PCA.reduce_data(TP)
    PA, PP = mg.amp_PCA.reconstruct_data(ra), mg.ph_PCA.reconstruct_data(rp)
    # one point per call: with an (N, 3) batch, get_red_coefficients returns the first row's prediction for
    # every row (it takes [0][0] of the network output); PE is unaffected (single points under jax.vmap)
    na, npc = [], []
    for i in range(len(TH)):
        ca, cp = mg.get_red_coefficients(TH[i:i + 1])
        na.append(np.asarray(ca, dtype=np.float64)[0]); npc.append(np.asarray(cp, dtype=np.float64)[0])
    na, npc = np.array(na), np.array(npc)
    NA, NP = mg.amp_PCA.reconstruct_data(na), mg.ph_PCA.reconstruct_data(npc)
    SA, SP = [], []
    for i in range(len(TH)):
        sa, sp = mg.get_raw_mode(TH[i:i + 1])
        SA.append(np.asarray(sa, np.float64)[0]); SP.append(np.asarray(sp, np.float64)[0])
    SA, SP = np.array(SA), np.array(SP)

    rows = {k: [] for k in ["pca", "regression", "total", "total_shipped_float32", "total_fixed_phase",
                            "regression_amp_only", "regression_phase_only"]
            + [f"pca_amp_K{k}" for k in range(1, Ka + 1)] + [f"pca_ph_K{k}" for k in range(1, Kp + 1)]}
    for i in range(len(TH)):
        hT, hP, hN = on_u(TA[i], TP[i]), on_u(PA[i], PP[i]), on_u(NA[i], NP[i])
        rows["pca"].append(mm(hT, hP)); rows["regression"].append(mm(hP, hN)); rows["total"].append(mm(hT, hN))
        rows["total_shipped_float32"].append(mm(hT, on_u(SA[i], SP[i])))
        rows["total_fixed_phase"].append(mm(hT, hN, maxphase=False))
        rows["regression_amp_only"].append(mm(hP, on_u(NA[i], PP[i])))
        rows["regression_phase_only"].append(mm(hP, on_u(PA[i], NP[i])))
        for k in range(1, Ka + 1):
            rows[f"pca_amp_K{k}"].append(mm(hT, on_u(mg.amp_PCA.reconstruct_data(ra[i:i + 1], K=k)[0], TP[i])))
        for k in range(1, Kp + 1):
            rows[f"pca_ph_K{k}"].append(mm(hT, on_u(TA[i], mg.ph_PCA.reconstruct_data(rp[i:i + 1], K=k)[0])))
        err_energy[i, j] = nu[i] ** 2 * np.vdot(hT - hN, hT - hN).real
        sig_energy[i, j] = nu[i] ** 2 * np.vdot(hT, hT).real
    rows["grid"] = D["grid_mismatch"][:, j].tolist()
    summ = {}
    for k, v in rows.items():
        v = np.maximum(np.asarray(v), 1e-16)
        summ[k] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()),
                       log10_median=float(np.log10(np.median(v))))
    res["modes"][f"{lm[0]}{lm[1]}"] = summ
    np.save(HERE / f"per_point_{lm[0]}{lm[1]}.npy", np.array([rows[k] for k in sorted(rows)]))
    print(f"({lm[0]},{lm[1]})  median mismatch: grid {summ['grid']['median']:.1e}  pca {summ['pca']['median']:.1e}  "
          f"regression {summ['regression']['median']:.1e}  [amp {summ['regression_amp_only']['median']:.1e}, "
          f"phase {summ['regression_phase_only']['median']:.1e}]  total {summ['total']['median']:.1e}  "
          f"(shipped f32 {summ['total_shipped_float32']['median']:.1e}; p90 total {summ['total']['p90']:.1e})", flush=True)

share = err_energy / err_energy.sum(1, keepdims=True)
res["orientation_averaged"] = dict(
    error_share_median={f"{l}{m}": float(np.median(share[:, j])) for j, (l, m) in enumerate(MODES)},
    error_share_mean={f"{l}{m}": float(np.mean(share[:, j])) for j, (l, m) in enumerate(MODES)},
    signal_share_median={f"{l}{m}": float(np.median((sig_energy / sig_energy.sum(1, keepdims=True))[:, j]))
                         for j, (l, m) in enumerate(MODES)},
    relative_error_energy_median=float(np.median(err_energy.sum(1) / sig_energy.sum(1))),
    relative_error_energy_22_only_median=float(np.median(err_energy[:, 0] / sig_energy[:, 0])))
print("share of the orientation-averaged error energy (median over points):",
      {k: round(v, 3) for k, v in res["orientation_averaged"]["error_share_median"].items()})
json.dump(res, open(a.out, "w"), indent=2)
print("wrote", a.out)
