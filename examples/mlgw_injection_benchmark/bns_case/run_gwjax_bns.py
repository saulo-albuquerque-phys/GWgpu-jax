#!/usr/bin/env python
"""gwgpu_jax acceptance-walk PE on the frozen mlgw_bns injection.

GPU half of the mlgw_bns_jax vs bilby BNS benchmark. Consumes the frozen FD
strain + PSD arrays written by `generate_injection.py` (checksum-verified
below) and recovers with the SAME mlgw_bns_jax (TEOBResumS-surrogate)
waveform used to make the injection, through the tc/phi_c-marginalised
reduced-basis (RB) likelihood already validated in
`examples/NEWParameter_Estimation_MLGW_BNS_JAX_GW170817_tc95_acceptance_walk_VSCode.ipynb`
— same PARAM_BOUNDS / PRIORS / TC_GRID / sampler settings, just pointed at
this frozen data instead of a real BayesWave-cleaned strain file.

11 free parameters (tc, phi_c analytically marginalised out): mc, q, chi_1,
chi_2, lambda_1, lambda_2, distance, inclination, psi, ra, dec.

Output: <outdir>/{posterior_samples.npz,result.json} — feed both to
make_comparison_plot.py together with the bilby result. Note result.json's
logZ/log_bayes_factor are on the tc/phi_c-marginalised likelihood; the bilby
side must use matching `time_marginalization=True, phase_marginalization=True`
for the evidences to be directly comparable (see run_bilby_bns.py).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", default=None, help="frozen data dir (default: ./data next to this script)")
parser.add_argument("--outdir", default="gwjax_bns_case")
parser.add_argument("--nlive", type=int, default=2000)
parser.add_argument("--n-target", type=int, default=80)
parser.add_argument("--max-mcmc", type=int, default=1500)
parser.add_argument("--num-delete", type=int, default=150)
parser.add_argument("--num-posterior", type=int, default=6000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-iters", type=int, default=20000,
                    help="cap on NS steps (lower it only for smoke tests)")
parser.add_argument("--n-bins", type=int, default=1600, help="RB likelihood frequency bins")
args, _unknown = parser.parse_known_args()

DATA = Path(args.data) if args.data else Path(__file__).resolve().parent / "data"
meta = json.load(open(DATA / "metadata.json"))


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


freqs_np = np.load(DATA / "frequency_array.npy")
for key, fname in [("frequency_array", "frequency_array.npy")] + [
        (f"{d}_{k}", f"{d}_{k}.npy") for d in meta["detectors"] for k in ("strain_fd", "psd")]:
    got = _sha(np.load(DATA / fname))
    want = meta["sha256_16"][key]
    if got != want:
        raise RuntimeError(f"checksum mismatch for {fname}: {got} != {want} "
                           "— data dir does not match the frozen injection metadata")
print("frozen mlgw_bns injection verified against checksums.")

# ── gwjax setup ───────────────────────────────────────────────────────────────
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import gwgpu_jax
from gwgpu_jax.gwgpu_jax_compatibility import gmst_from_gps
from gwgpu_jax.gwgpu_jax_relative_binning import build_rb_likelihood_tc_phi_marg
from gwgpu_jax.mlgw_jax.mlgw_bns_jax_waveform_generator import MLGWBNSGenerator

grid = gwgpu_jax.TimeFrequencyGrid(
    meta["duration"], meta["sampling_frequency"],
    f_min=meta["minimum_frequency"], f_max=meta["maximum_frequency"])
assert np.array_equal(np.asarray(grid.frequency_domain_array), freqs_np)

net = gwgpu_jax.Network.from_names(meta["detectors"], grid)
for ifo in net.interferometers:
    ifo.load_data(jnp.asarray(np.load(DATA / f"{ifo.name}_strain_fd.npy")), domain="fd")
    ifo.psd = jnp.asarray(np.load(DATA / f"{ifo.name}_psd.npy"))
    ifo._weight = None
net.gmst = gmst_from_gps(meta["trigger_time"])

# ── mlgw_bns_jax waveform (surrogate of TEOBResumS) ─────────────────────────
_bns_gen = MLGWBNSGenerator()
_predict = _bns_gen.predict


def mc_q_to_m1_m2(mc, q):
    m1 = mc * (1.0 + q) ** (1.0 / 5.0) / q ** (3.0 / 5.0)
    return m1, q * m1


def waveform_fn(params, freqs):
    m1, m2 = mc_q_to_m1_m2(params["mc"], params["q"])
    total_mass = m1 + m2
    q_mlgw = m1 / m2
    mlgw_p = jnp.stack([
        q_mlgw, params["lambda_1"], params["lambda_2"],
        params["chi_1"], params["chi_2"],
    ])
    hp, hc = _predict(
        mlgw_p, freqs,
        total_mass=total_mass, distance_mpc=params["distance"],
        inclination=params["inclination"],
    )
    phase = jnp.exp(-1j * params["phi_c"])
    return hp * phase, hc * phase


# ── RB tc/phi_c-marginalised likelihood, fiducial = the injection itself
#    (phi_c must be 0 there — true here since this is a fresh injection, not
#    real data with an unknown true point) ───────────────────────────────────
inj = meta["injection"]
TC0 = meta["tc_in_segment"]
FIDUCIAL = {
    "mc": inj["chirp_mass"], "q": inj["mass_ratio"],
    "chi_1": inj["chi_1"], "chi_2": inj["chi_2"],
    "lambda_1": inj["lambda_1"], "lambda_2": inj["lambda_2"],
    "distance": inj["luminosity_distance"], "inclination": inj["theta_jn"],
    "ra": inj["ra"], "dec": inj["dec"], "psi": inj["psi"],
    "tc": TC0, "phi_c": 0.0,
}
TC_GRID = np.linspace(TC0 - 1e-3, TC0 + 1e-3, 800)

print("Building tc+phi-marginalised RB log-likelihood ...")
t0 = time.perf_counter()
log_L_tp_marg, rb = build_rb_likelihood_tc_phi_marg(
    network=net, waveform_fn=waveform_fn, fiducial_params=FIDUCIAL,
    tc_grid=TC_GRID, n_bins=args.n_bins, gmst=net.gmst, verbose=True,
)
print(f"built in {time.perf_counter()-t0:.1f} s")

# ── Priors — identical to the real-GW170817 notebook, centred on this
#    injection's mc instead of GW170817's ───────────────────────────────────
PARAM_BOUNDS = {
    "mc":          (inj["chirp_mass"] - 0.005, inj["chirp_mass"] + 0.005),
    "q":           (0.6, 1.0),
    "chi_1":       (-0.15, 0.15),
    "chi_2":       (-0.15, 0.15),
    "lambda_1":    (5.0, 1200.0),
    "lambda_2":    (5.0, 1200.0),
    "distance":    (1.0, 30.0),
    "inclination": (0.0, float(jnp.pi)),
    "psi":         (0.0, float(jnp.pi)),
    "ra":          (0.0, 2.0 * float(jnp.pi)),
    "dec":         (-float(jnp.pi) / 2, float(jnp.pi) / 2),
}
PRIORS = {
    "distance":    "volumetric",
    "inclination": "sin",
    "dec":         "cos",
}

sampler = gwgpu_jax.GWgpu_jaxAcceptanceWalkSampler.from_loglikelihood(
    loglikelihood_fn=log_L_tp_marg,
    param_bounds=PARAM_BOUNDS,
    priors=PRIORS,
    periodic_params=("ra",),
)
print(f"sampling dimension : {len(sampler.param_bounds)}")
print(f"free parameters    : {list(sampler.param_bounds)}")

t0 = time.perf_counter()
result = sampler.run(
    rng_key               = jax.random.PRNGKey(args.seed),
    num_live              = args.nlive,
    n_target              = args.n_target,
    max_mcmc              = args.max_mcmc,
    num_delete            = args.num_delete,
    max_iterations        = args.max_iters,
    log_dlogz_target      = -3,
    num_posterior_samples = args.num_posterior,
    verbose               = True,
)
elapsed = time.perf_counter() - t0

noise_logl = float(sum(i.log_likelihood_data(jnp.zeros_like(i.strain_data_fd))
                       for i in net.interferometers))

outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
post = {k: np.asarray(v) for k, v in result.posterior_samples.items()}
np.savez_compressed(outdir / "posterior_samples.npz", **post)
json.dump(dict(
    logZ=float(result.logZ), logZ_err=float(result.logZ_err),
    log_noise_evidence=noise_logl,
    log_bayes_factor=float(result.logZ) - noise_logl,
    ess=float(result.ess), n_iterations=int(result.n_iterations),
    elapsed_s=elapsed, start_time=meta["start_time"],
    trigger_time=meta["trigger_time"], injection=meta["injection"],
    config=dict(nlive=args.nlive, num_delete=args.num_delete, n_target=args.n_target,
                max_mcmc=args.max_mcmc, log_dlogz_target=-3, seed=args.seed,
                n_bins=args.n_bins, tc_grid_halfwidth_s=1e-3,
                waveform="mlgw_bns_jax (TEOBResumS surrogate), tc/phi_c RB-marginalised"),
), open(outdir / "result.json", "w"), indent=2)

print(f"\nlogZ             = {result.logZ:.4f} +/- {result.logZ_err:.4f}")
print(f"log_bayes_factor = {result.logZ - noise_logl:.4f}")
print(f"ESS = {result.ess:.0f}   steps = {result.n_iterations}   "
      f"wall time = {elapsed/3600:.2f} h")
print(f"Saved {outdir}/posterior_samples.npz and {outdir}/result.json")
