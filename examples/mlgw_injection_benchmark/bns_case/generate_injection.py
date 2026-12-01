#!/usr/bin/env python
"""Generate the frozen BNS injection for the mlgw_bns_jax vs bilby benchmark.

A "golden" BNS injection through `mlgw_bns_jax` (a surrogate of TEOBResumS —
see `mlgw_bns/README.md`), consistent with the trained/prior box of the
existing real-GW170817 notebook
(`examples/NEWParameter_Estimation_MLGW_BNS_JAX_GW170817_tc95_acceptance_walk_VSCode.ipynb`).

Downstream, `run_gwjax_bns.py` recovers with the same mlgw_bns_jax model
through the tc/phi_c-marginalised reduced-basis (RB) likelihood already
validated in that notebook; `run_bilby_bns.py` recovers with LAL
`TEOBResumS` (implemented natively as a TD approximant in this LALSimulation
build — verified locally) with matching phase/time marginalization, so both
sides again compare the same underlying physical model.

Before freezing, this script also cross-checks the mlgw_bns injection
against an independent ripplegw `IMRPhenomD_NRTidalv2` waveform at the same
parameters (mismatch + logL delta), triangulating: mlgw surrogate vs ripple
analytic (point-particle + tidal) vs (downstream) LAL TEOBResumS.

Output: `data/` (frequency_array.npy, PSD + strain per IFO) + `metadata.json`
— consumed by both `run_gwjax_bns.py` and `run_bilby_bns.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--outdir", default=None, help="output dir (default: ./data next to this script)")
parser.add_argument("--distance", type=float, default=12.3, help="luminosity distance [Mpc]")
parser.add_argument("--seed", type=int, default=5678, help="noise realisation seed")
args = parser.parse_args()

OUT = Path(args.outdir) if args.outdir else Path(__file__).resolve().parent / "data"
OUT.mkdir(parents=True, exist_ok=True)

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import gwgpu_jax
from gwgpu_jax.gwgpu_jax_compatibility import gmst_from_gps

# ── Detector network: GW170817-standard 128 s @ 4096 Hz, 23-1500 Hz, H1+L1+V1
DURATION, SAMPLING_RATE = 128.0, 4096.0
F_MIN, F_MAX = 23.0, 1500.0
TC0 = 0.95 * DURATION                  # matches the real-data notebook's tc convention
TRIGGER_TIME = 1187008882.4            # arbitrary but realistic GPS epoch (GW170817-era)
START_TIME = TRIGGER_TIME - TC0

grid = gwgpu_jax.TimeFrequencyGrid(
    duration=DURATION, sampling_rate=SAMPLING_RATE, f_min=F_MIN, f_max=F_MAX,
)
net = gwgpu_jax.Network.from_names(["H1", "L1", "V1"], grid)   # default aLIGO/AdV design PSD
net.gmst = gmst_from_gps(TRIGGER_TIME)

# ── Injection parameters ("golden": inside the trained mc/q box, moderate
#    inclination — deliberately NOT GW170817's near-edge-on configuration,
#    whose distance-inclination degeneracy is already characterised in
#    memory mlgw-bns-distance-degeneracy-not-bug; a golden case here should
#    be well-constrained instead) ─────────────────────────────────────────
NGC4993_RA, NGC4993_DEC = 3.44616, -0.408084
INJECTION = dict(
    mc=1.1975, q=0.85, chi_1=0.02, chi_2=-0.01,
    lambda_1=400.0, lambda_2=450.0,
    distance=args.distance, inclination=1.0,
    ra=NGC4993_RA, dec=NGC4993_DEC, psi=0.0, phi_c=0.0, tc=TC0,
)


def mc_q_to_m1_m2(mc, q):
    m1 = mc * (1.0 + q) ** (1.0 / 5.0) / q ** (3.0 / 5.0)
    return m1, q * m1


m1, m2 = mc_q_to_m1_m2(INJECTION["mc"], INJECTION["q"])
print(f"m1={float(m1):.4f} Msun  m2={float(m2):.4f} Msun  (from mc={INJECTION['mc']}, q={INJECTION['q']})")

# ── mlgw_bns_jax waveform, self-contained (recipe from the real-GW170817
#    notebook, cell 12) — a surrogate of TEOBResumS ─────────────────────────
from gwgpu_jax.mlgw_jax.mlgw_bns_jax_waveform_generator import MLGWBNSGenerator

_bns_gen = MLGWBNSGenerator()
_predict = _bns_gen.predict


def mlgw_bns_waveform_fn(params, freqs):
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


t0 = time.perf_counter()
mlgw_params = {k: jnp.asarray(v) for k, v in INJECTION.items()
               if k not in ("ra", "dec", "psi", "tc")}
hp_mlgw, hc_mlgw = mlgw_bns_waveform_fn(mlgw_params, grid.frequency_domain_array)
print(f"mlgw_bns_jax (TEOBResumS surrogate) evaluated in {time.perf_counter()-t0:.1f} s")

# ── Project onto H1/L1/V1 and inject ─────────────────────────────────────────
freqs = grid.frequency_domain_array
gmst = float(net.gmst)
ra, dec, psi = INJECTION["ra"], INJECTION["dec"], INJECTION["psi"]
h_dict = {}
for ifo in net.interferometers:
    Fp, Fc = ifo.antenna_pattern(ra, dec, psi, gmst)
    dt_ifo = ifo.time_delay_from_geocenter(ra, dec, gmst)
    h_dict[ifo.name] = gwgpu_jax.waveform_projection_fd(
        hp_mlgw, hc_mlgw, Fp, Fc, freqs, INJECTION["tc"] + dt_ifo)

snrs = net.optimal_snr(h_dict)
net_snr = float(net.network_optimal_snr(h_dict))
print("mlgw_bns injection:")
for name, snr in snrs.items():
    print(f"    {name}: SNR = {float(snr):.2f}")
print(f"    network SNR = {net_snr:.2f}")

net.generate_noise(seed=args.seed)
net.inject_signal(h_dict, domain="fd")

# ── Ripplegw triangulation check (IMRPhenomD_NRTidalv2, tidal-capable) ──────
from ripplegw.waveforms.IMRPhenomD_NRTidalv2 import gen_IMRPhenomD_NRTidalv2_hphc

Mc = INJECTION["mc"]
eta = INJECTION["q"] / (1.0 + INJECTION["q"]) ** 2
ripple_theta = jnp.array([
    Mc, eta, INJECTION["chi_1"], INJECTION["chi_2"],
    INJECTION["lambda_1"], INJECTION["lambda_2"],
    INJECTION["distance"], 0.0, INJECTION["phi_c"], INJECTION["inclination"],
])
hp_ripple, hc_ripple = gen_IMRPhenomD_NRTidalv2_hphc(
    freqs, ripple_theta, F_MIN, use_lambda_tildes=False)
band_mask = grid.frequency_mask
hp_ripple = jnp.where(band_mask, hp_ripple, 0.0)
hc_ripple = jnp.where(band_mask, hc_ripple, 0.0)

print("\nripplegw (IMRPhenomD_NRTidalv2) triangulation check:")
TC_SCAN = np.linspace(-0.01, 0.01, 201)   # mlgw_bns's FD generator uses the
                                          # standard tc=0-at-projection convention
                                          # (no TD-grid indirection like mlgw_bbh),
                                          # so no large offset is expected — this
                                          # is a narrow robustness scan.
for ifo in net.interferometers:
    Fp, Fc = ifo.antenna_pattern(ra, dec, psi, gmst)
    dt_ifo = ifo.time_delay_from_geocenter(ra, dec, gmst)
    h_mlgw_ifo = h_dict[ifo.name]
    w = ifo.weight
    norm_mlgw = jnp.sqrt(jnp.sum(jnp.abs(h_mlgw_ifo) ** 2 * w))

    best_overlap, best_dtc, best_h_ripple = -1.0, 0.0, None
    for dtc in TC_SCAN:
        h_r = gwgpu_jax.waveform_projection_fd(
            hp_ripple, hc_ripple, Fp, Fc, freqs, INJECTION["tc"] + dt_ifo + dtc)
        num = jnp.sum(jnp.conj(h_mlgw_ifo) * h_r * w)
        den = norm_mlgw * jnp.sqrt(jnp.sum(jnp.abs(h_r) ** 2 * w))
        ov = float(jnp.abs(num) / den)
        if ov > best_overlap:
            best_overlap, best_dtc, best_h_ripple = ov, float(dtc), h_r

    logl_mlgw = float(ifo.log_likelihood_data(h_mlgw_ifo))
    logl_ripple = float(ifo.log_likelihood_data(best_h_ripple))
    print(f"    {ifo.name}: time-and-phase-maximized overlap={best_overlap:.6f}  "
          f"mismatch={1.0-best_overlap:.2e}  (best dtc={best_dtc*1e3:+.3f} ms)  "
          f"logL(mlgw)={logl_mlgw:+.3f}  logL(ripple)={logl_ripple:+.3f}  "
          f"delta={logl_mlgw-logl_ripple:+.4f}")

# ── Freeze to data/ + metadata.json ──────────────────────────────────────────
freqs_np = np.asarray(freqs)
np.save(OUT / "frequency_array.npy", freqs_np)
for ifo in net.interferometers:
    np.save(OUT / f"{ifo.name}_strain_fd.npy", np.asarray(ifo.strain_data_fd))
    np.save(OUT / f"{ifo.name}_psd.npy", np.asarray(ifo.psd))


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


sha = {"frequency_array": _sha(freqs_np)}
for ifo in net.interferometers:
    sha[f"{ifo.name}_strain_fd"] = _sha(np.asarray(ifo.strain_data_fd))
    sha[f"{ifo.name}_psd"] = _sha(np.asarray(ifo.psd))

meta = dict(
    source="generated by generate_injection.py — mlgw_bns_jax (TEOBResumS surrogate)",
    event="golden synthetic BNS injection for the mlgw_bns_jax vs bilby benchmark",
    injection=dict(
        chirp_mass=INJECTION["mc"], mass_ratio=INJECTION["q"],
        chi_1=INJECTION["chi_1"], chi_2=INJECTION["chi_2"],
        lambda_1=INJECTION["lambda_1"], lambda_2=INJECTION["lambda_2"],
        luminosity_distance=INJECTION["distance"], theta_jn=INJECTION["inclination"],
        psi=INJECTION["psi"], phase=INJECTION["phi_c"],
        geocent_time=TRIGGER_TIME, ra=INJECTION["ra"], dec=INJECTION["dec"],
        mass_1=float(m1), mass_2=float(m2),
    ),
    duration=DURATION, sampling_frequency=SAMPLING_RATE,
    minimum_frequency=F_MIN, maximum_frequency=F_MAX,
    start_time=START_TIME, trigger_time=TRIGGER_TIME,
    tc_in_segment=TC0, reference_frequency=F_MIN,
    detectors=net.names, noise_seed=args.seed,
    network_optimal_snr_of_injected_template=net_snr,
    per_ifo_optimal_snr={k: float(v) for k, v in snrs.items()},
    sha256_16=sha,
)
json.dump(meta, open(OUT / "metadata.json", "w"), indent=2)
print(f"\nfrozen BNS injection written to {OUT}")
