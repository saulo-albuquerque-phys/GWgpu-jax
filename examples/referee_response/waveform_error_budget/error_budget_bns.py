#!/usr/bin/env python
"""Error budget of the mlgw-bns surrogate used by mlgw-bns-jax (referee 1, comment 2; referee 2, major 3).

mlgw-bns models the residuals of TEOBResumSPA with respect to a post-Newtonian baseline, on downsampled
frequency grids (amplitude and phase), compresses them with a 30-component PCA and regresses the PCA
coefficients with a neural network. For test points drawn from the training ranges we build
  T  TEOBResumSPA (target), sampled at the model's downsampling indices,
  P  T's residuals projected onto the PCA basis (30 components, and fewer), recomposed,
  N  the network prediction (Model.default(), whose weights mlgw-bns-jax uses to machine precision),
and compute, with mlgw-bns's own mismatch (ET-D PSD from 5 Hz, maximised over time; the phase is
free since we take |<a|b>|):
  downsampling  full-resolution T vs T interpolated from the downsampled grid,
  pca           T vs P,   regression  P vs N,   total  T vs N.

TEOBResumS (EOBRun_module) and mlgw-bns (Python <= 3.10) live in different environments here, so the
script runs in three steps; the TEOBResumS calls are exactly the ones mlgw-bns would make:
    venv_perf39/bin/python error_budget_bns.py record --n 300           -> bns_teob_calls.pkl
    ~/.venvs/romjax-jim/bin/python error_budget_bns.py teob              -> bns_teob_outputs.npz
    venv_perf39/bin/python error_budget_bns.py replay                    -> error_budget_bns.json
"""
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["record", "teob", "replay"])
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--calls", default=str(HERE / "bns_teob_calls.pkl"))
ap.add_argument("--outputs", default=str(HERE / "bns_teob_outputs.npz"))
ap.add_argument("--out", default=str(HERE / "error_budget_bns.json"))
ap.add_argument("--procs", type=int, default=4)
a = ap.parse_args()


def _teob(d):
    from EOBRun_module import EOBRunPy
    d = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()}
    if FREQS is not None:
        d["freqs"] = FREQS
    f, rh, ih, _, _ = EOBRunPy(d)
    return np.asarray(f), np.asarray(rh), np.asarray(ih)


FREQS = None
if a.step == "teob":
    import multiprocessing as mp
    calls = pickle.load(open(a.calls, "rb"))
    fz = Path(a.calls).with_suffix(".freqs.npy")
    if fz.exists():
        FREQS = [float(x) for x in np.load(fz)]          # identical for every call; set before forking
    with mp.get_context("fork").Pool(a.procs) as pool:      # fork: workers must not re-run this script
        outs = []
        for k, o in enumerate(pool.imap(_teob, calls)):
            outs.append(o)
            if (k + 1) % 25 == 0:
                print(f"{k + 1}/{len(calls)}", flush=True)
    # plain arrays (npz): the replay step runs with NumPy 1.x, which cannot unpickle NumPy 2 arrays
    np.savez(a.outputs, **{f"{k}_{i}": o[j] for i, o in enumerate(outs) for j, k in enumerate("fri")})
    print("wrote", a.outputs)
    sys.exit()

from mlgw_bns.dataset_generation import Residuals, TEOBResumSGenerator  # noqa: E402
from mlgw_bns.model import Model  # noqa: E402
from mlgw_bns.model_validation import ValidateModel  # noqa: E402

model = Model.default()
ds = model.dataset
vm = ValidateModel(model, psd_name="ET")
params = vm.param_set(a.n, seed=a.seed)

if a.step == "record":
    calls = []

    first_freqs = []

    def recorder(d):
        d = dict(d)
        n = len(d["freqs"]) if "freqs" in d else ds.waveform_length + 256
        f = np.asarray(d["freqs"]) if "freqs" in d else np.arange(n) * d["df"]
        if "freqs" in d:                          # identical for every call: keep one copy only
            fr = np.asarray(d.pop("freqs"))
            if not first_freqs:
                first_freqs.append(fr)
            assert np.array_equal(fr, first_freqs[0])
        calls.append(d)
        return f, np.ones(n), np.zeros(n), None, None

    ds.waveform_generator = TEOBResumSGenerator(recorder)
    ds.generate_waveforms_from_params(params, model.downsampling_indices)
    if first_freqs:
        np.save(Path(a.calls).with_suffix(".freqs.npy"), first_freqs[0])
    pickle.dump(calls, open(a.calls, "wb"))
    print(f"recorded {len(calls)} TEOBResumS calls -> {a.calls}")
    sys.exit()

# ---- replay -----------------------------------------------------------------------------------
_z = np.load(a.outputs)
outs = iter([(_z[f"f_{i}"], _z[f"r_{i}"], _z[f"i_{i}"]) for i in range(len(_z.files) // 3)])
ds.waveform_generator = TEOBResumSGenerator(lambda d: (*next(outs), None, None))
full = []                                   # full-resolution TEOB, for the downsampling error
_eob = ds.waveform_generator.effective_one_body_waveform


def eob_keep(par, freqs=None):
    f, amp, phi = _eob(par, freqs)
    full.append((amp, phi))
    return f, amp, phi


ds.waveform_generator.effective_one_body_waveform = eob_keep
T = ds.generate_waveforms_from_params(params, model.downsampling_indices)

idx = model.downsampling_indices
wpl = params.waveform_parameters(ds)
f_amp, f_phi = ds.frequencies[idx.amplitude_indices], ds.frequencies[idx.phase_indices]
gen = ds.waveform_generator
amp_res = np.log(T.amplitudes / np.array([gen.post_newtonian_amplitude(p, f_amp) for p in wpl]))
phi_res = T.phases - np.array([gen.post_newtonian_phase(p, f_phi) for p in wpl])
res = Residuals(amp_res, phi_res)
res.flatten_phase(f_phi)                     # as for the training set (a linear phase = time shift)

pca, pdata = model.pca_model, model.pca_data
red = pca.reduce_data(res.combined, pdata)


def recompose(red_k):
    comb = pca.reconstruct_data(red_k, pdata)
    return ds.recompose_residuals(Residuals.from_combined_residuals(comb, idx.numbers_of_points), params, idx)


P = {K: recompose(np.where(np.arange(red.shape[1]) < K, red, 0.0)) for K in (5, 10, 20, 30)}
N = model.predict_waveforms_bulk(params, model.nn)

# full-resolution target on the PSD grid vs the downsampled one (both through mlgw-bns' interpolation)
from mlgw_bns.resample_residuals import cartesian_waveforms_at_frequencies  # noqa: E402
fz = ds.hz_to_natural_units(vm.frequencies)
f_all = ds.frequencies
cart_full = []
for amp, phi in full:
    cart_full.append(np.interp(fz, f_all, amp) * np.exp(1j * np.interp(fz, f_all, phi)))
cart_T = cartesian_waveforms_at_frequencies(T, fz, ds, model.downsampling_training, idx)

out = dict(n_points=a.n, psd="ET-D (mlgw-bns ET_psd.txt)", f_min_hz=float(vm.frequencies[0]),
           f_max_hz=float(vm.frequencies[-1]), ranges=str(ds.parameter_ranges), pca_components=int(red.shape[1]),
           metric="mlgw-bns ValidateModel.mismatch: 1 - max_t |(a|b)| / sqrt((a|a)(b|b))")
rows = dict(downsampling=[vm.mismatch(x, y) for x, y in zip(cart_full, cart_T)],
            pca=vm.mismatch_array(T, P[30]), regression=vm.mismatch_array(P[30], N), total=vm.mismatch_array(T, N))
for K in (5, 10, 20):
    rows[f"pca_K{K}"] = vm.mismatch_array(T, P[K])
for k, v in rows.items():
    v = np.maximum(np.asarray(v, float), 1e-16)
    out[k] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()))
    print(f"{k:13s} median {out[k]['median']:.2e}  p90 {out[k]['p90']:.2e}  max {out[k]['max']:.2e}")
np.savez(HERE / "error_budget_bns_per_point.npz", params=params.parameter_array, **{k: np.array(v) for k, v in rows.items()})
json.dump(out, open(a.out, "w"), indent=2)
print("wrote", a.out)
