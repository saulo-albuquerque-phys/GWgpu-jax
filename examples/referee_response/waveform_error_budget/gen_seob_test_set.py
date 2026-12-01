#!/usr/bin/env python
"""Step 1 of the mlgw-jax error budget (pyseobnr environment): SEOBNRv5HM test waveforms in exactly the
representation the surrogate was trained on (referee 1, comment 2).

For each test point (q = m1/m2 in [1, 10], chi_1z, chi_2z in [-0.9, 0.9], uniform; total mass 20 Msun, as in the
training set) we follow paper_jax/generate_dataset/pyseobnr_dataset.py and mlgw.GW_helper.create_dataset_TD:
  amplitude  |h_lm| / (G M / c^2 d_L) / nu,   phase  unwrap(arg h_lm),
  time       (t - t_peak) / M  with t_peak from locate_peak on the (2,2) amplitude,
  linear interpolation onto the model time grid (times.dat), phase set to zero at the first grid point.
The training-set seed is not reused: the points are drawn with a fixed, different seed.

We also store, per mode, the mismatch between the native pyseobnr mode (resampled at 4096 Hz in physical
time) and the same mode after passing through the 2000-point model grid: this is the grid representation
error, the part of the total error that the surrogate cannot remove whatever its PCA and networks.

    ~/.venvs/romjax-jim/bin/python gen_seob_test_set.py --n 1500 --out seob_test_set.npz --procs 4
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import scipy.signal

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--procs", type=int, default=4)
ap.add_argument("--t-step", type=float, default=1e-4)
ap.add_argument("--srate-check", type=float, default=4096.0)
ap.add_argument("--model-dir", default=os.path.join(os.path.dirname(__file__), "../../../gwgpu_jax/mlgw_jax/mlgw_bbh_jax/mlgw/TD_models/model_4"))
ap.add_argument("--out", default="seob_test_set.npz")
a = ap.parse_args()

MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)]
PREFACTOR = 4.7864188273360336e-20  # G/c^2 * Msun/Mpc
M_TOT, T_COAL = 20.0, 2.0
GRID = np.loadtxt(os.path.join(a.model_dir, "22/times.dat"))


def locate_peak(amp, start=0.3):
    i0 = int(len(amp) * start)
    ext = scipy.signal.argrelextrema(np.abs(amp[i0:]), np.greater)
    return (ext[0][0] if len(ext[0]) else np.argmax(np.abs(amp[i0:]))) + i0


def f_minimum(tau, q, M):
    return 151 * np.power(np.square(1 + q) / (q * np.abs(tau)), 3 / 8) / M


def mm_flat(a_, b_):
    """1 - |<a,b>| / (|a||b|), flat noise, phase-maximised; time domain on a uniform grid."""
    return 1.0 - np.abs(np.vdot(a_, b_)) / np.sqrt(np.vdot(a_, a_).real * np.vdot(b_, b_).real)


def one(theta):
    from pyseobnr.generate_waveform import GenerateWaveform
    q, s1, s2 = theta
    m2 = M_TOT / (1 + q); m1 = q * m2; nu = q / (1 + q) ** 2
    g = GenerateWaveform(dict(mass1=m1, mass2=m2, spin1x=0., spin1y=0., spin1z=s1, spin2x=0., spin2y=0.,
                              spin2z=s2, deltaT=a.t_step, f22_start=0.9 * f_minimum(T_COAL, q, M_TOT),
                              phi_ref=0., distance=1., approximant="SEOBNRv5HM", ModeArray=MODES))
    _, hlm = g.generate_td_modes()
    amp22 = np.abs(hlm[(2, 2)]) / (PREFACTOR * M_TOT) / nu
    n = amp22.size
    t_full = np.linspace(0.0, n * a.t_step, n)                         # as in the training script
    t_full = (t_full - t_full[locate_peak(amp22)]) / M_TOT
    # uniform physical-time grid for the grid-representation check (same span as the model grid)
    tu = np.arange(GRID[0] * M_TOT, GRID[-1] * M_TOT, 1.0 / a.srate_check) / M_TOT
    amps, phs, grid_mm = [], [], []
    for lm in MODES:
        A = np.abs(hlm[lm]) / (PREFACTOR * M_TOT) / nu
        P = np.unwrap(np.angle(hlm[lm]))
        Ag, Pg = np.interp(GRID, t_full, A), np.interp(GRID, t_full, P)
        Pg = Pg - Pg[0]
        amps.append(Ag); phs.append(Pg)
        native = np.interp(tu, t_full, A) * np.exp(1j * np.interp(tu, t_full, P))
        via_grid = np.interp(tu, GRID, Ag) * np.exp(1j * np.interp(tu, GRID, Pg))
        grid_mm.append(mm_flat(native, via_grid))
    return np.array(amps), np.array(phs), np.array(grid_mm)


if __name__ == "__main__":
    rng = np.random.default_rng(a.seed)
    TH = np.column_stack([rng.uniform(1, 10, a.n), rng.uniform(-0.9, 0.9, a.n), rng.uniform(-0.9, 0.9, a.n)])
    with Pool(a.procs) as pool:
        res = []
        for k, r in enumerate(pool.imap(one, TH, chunksize=4)):
            res.append(r)
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{a.n}", flush=True)
    np.savez_compressed(a.out, theta=TH, grid=GRID, modes=np.array(MODES),
                        amp=np.array([r[0] for r in res]), ph=np.array([r[1] for r in res]),
                        grid_mismatch=np.array([r[2] for r in res]), m_tot=M_TOT, t_step=a.t_step)
    print("wrote", a.out)
