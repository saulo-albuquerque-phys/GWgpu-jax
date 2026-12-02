#!/usr/bin/env python
"""Unified benchmark of the two JAX waveform generators (referee 1 comment 4; referee 2 minor comments 1-2).

mlgw-jax and mlgw-bns-jax are timed in ONE software environment (the same JAX/jaxlib, double precision), on
the same machine, with the thread count fixed explicitly, in the configurations of Sec. III:

  bbh_td_hm     mlgw-jax, time domain, 7 modes, 10 s at 8192 Hz            (Fig. 4)
  bbh_fd_hm     mlgw-jax, frequency domain (TD + taper + FFT), same grid    (Fig. 4)
  bbh_td_22     mlgw-jax, time domain, (2,2), 10 s at 2048 Hz              (Fig. 5)
  bbh_fd_22     mlgw-jax, frequency domain, (2,2), 10 s at 2048 Hz         (Fig. 5)
  xas_fd        ripple IMRPhenomXAS, 10 s at 2048 Hz, 15-1024 Hz           (Fig. 5)
  bns_fd        mlgw-bns-jax, 4 s at 2048 Hz, 20-1024 Hz (4017 freqs)      (Fig. 7)

Parameters as in Sec. III: BBH M = 20 Msun, q in [0.1, 1], chi in [-0.9, 0.9], cos(iota) in [-1, 1];
BNS M in [2.4, 3.1], q in [0.5, 1], chi in [-0.5, 0.5], Lambda in [5, 5000], d in [20, 120] Mpc.

For each configuration:
  compile_s           first call (trace + XLA compilation), paid once per process
  serial_*            single-waveform latency over --n-serial calls (inputs pre-built on the device)
  batch_B_per_wf      per-waveform time of a jax.vmap batch of size B (median of 5 runs)

Threads: XLA's CPU backend multithreads by default. With --threads 1 the process is restricted to one
thread (XLA_FLAGS --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1, and the OMP/MKL/
OpenBLAS variables), set before JAX is imported; on Linux the process is also pinned to one core.

    python bench_generators.py --threads 1   --out cpu_1thread.json
    python bench_generators.py --threads all --out cpu_allthreads.json
    python bench_generators.py --device gpu  --out gpu.json      (Colab A100)
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
ap.add_argument("--threads", default="all", help="'1' or 'all' (CPU only)")
ap.add_argument("--n-serial", type=int, default=500)
ap.add_argument("--batches", default=None, help="comma-separated batch sizes (default: CPU 10,100,1000; GPU up to 1e5)")
ap.add_argument("--configs", default="bbh_td_hm,bbh_fd_hm,bbh_td_22,bbh_fd_22,xas_fd,bns_fd")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()

if a.device == "cpu":
    os.environ["JAX_PLATFORMS"] = "cpu"
    if a.threads == "1":
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").strip()
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import contextlib, io  # noqa: E402,E401

rng = np.random.default_rng(a.seed)
batches = ([int(float(b)) for b in a.batches.split(",")] if a.batches else
           ([10, 100, 1000] if a.device == "cpu" else [10, 100, 1000, 10000, 100000]))


def tukey_asym(n, al=0.1, ar=0.001):
    x = jnp.linspace(0.0, 1.0, n)
    w = jnp.ones_like(x)
    w = jnp.where(x < al / 2, 0.5 * (1 + jnp.cos(2 * jnp.pi * (x / al - 0.5))), w)
    return jnp.where(x > 1 - ar / 2, 0.5 * (1 + jnp.cos(2 * jnp.pi * ((x - 1) / ar + 0.5))), w)


def bbh_thetas(n):
    q = rng.uniform(0.1, 1.0, n)
    m1, m2 = 20.0 / (1 + q), 20.0 * q / (1 + q)
    return np.column_stack([m1, m2, rng.uniform(-.9, .9, n), rng.uniform(-.9, .9, n), np.full(n, 400.0),
                            np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n)])


def build(name):
    """Return (single-waveform function f(theta), theta sampler, description)."""
    if name.startswith("bbh"):
        with contextlib.redirect_stdout(io.StringIO()):
            from gwgpu_jax.mlgw_jax.mlgw_bbh_jax_waveform_generator import MLGWBBHGenerator
            g = BBH_GEN.setdefault("g", MLGWBBHGenerator(4))
        hm = name.endswith("hm")
        srate = 8192.0 if hm else 2048.0
        n = int(10 * srate)
        t = jnp.asarray(np.arange(n) / srate - 10.0 + 0.1)          # 10 s ending 0.1 s after the peak
        modes = None if hm else (2, 2)
        w = tukey_asym(n)

        def td(th):
            return g._gen.get_WF(th, t, modes=modes)

        def fd(th):
            hp, hc = td(th)
            return jnp.fft.rfft(hp * w) / srate, jnp.fft.rfft(hc * w) / srate

        return (fd if "_fd_" in name else td), bbh_thetas, f"{'7 modes' if hm else '(2,2)'}, 10 s at {srate:.0f} Hz"
    if name == "xas_fd":
        try:
            from ripplegw.waveforms import IMRPhenomXAS
        except ImportError:  # ripplegw >= 0.5 moved the CBC models
            from ripplegw.waveforms.cbc.IMRPhenomX import IMRPhenomXAS
        f = jnp.arange(15.0, 1024.0 + 1e-9, 0.1)

        def xas(th):
            m1, m2, c1, c2, d, inc, ph = th[0], th[1], th[2], th[3], th[4], th[5], th[6]
            mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
            eta = m1 * m2 / (m1 + m2) ** 2
            return IMRPhenomXAS.gen_IMRPhenomXAS_hphc(f, jnp.stack([mc, eta, c1, c2, d, 0.0, ph, inc]), 20.0)

        return xas, bbh_thetas, "IMRPhenomXAS, 10 s at 2048 Hz, 15-1024 Hz"
    if name == "bns_fd":
        from gwgpu_jax.mlgw_jax.mlgw_bns_jax_waveform_generator import MLGWBNSGenerator
        pred = MLGWBNSGenerator().predict
        f = jnp.arange(20.0, 1024.0 + 1e-9, 0.25)

        def bns(th):
            return pred(th[:5], f, total_mass=th[5], distance_mpc=th[6], inclination=th[7])

        def thetas(n):
            q = rng.uniform(0.5, 1.0, n)
            return np.column_stack([1 / q, rng.uniform(5, 5000, n), rng.uniform(5, 5000, n), rng.uniform(-.5, .5, n),
                                    rng.uniform(-.5, .5, n), rng.uniform(2.4, 3.1, n), rng.uniform(20, 120, n),
                                    np.arccos(rng.uniform(-1, 1, n))])
        return bns, thetas, "mlgw-bns-jax, 4 s at 2048 Hz, 20-1024 Hz (4017 frequencies)"
    raise ValueError(name)


BBH_GEN = {}


def ready(x):
    return jax.block_until_ready(x)


res = dict(device=str(jax.devices()[0]), platform=platform.platform(), processor=platform.processor(),
           cpu_count=os.cpu_count(), threads=a.threads if a.device == "cpu" else None,
           xla_flags=os.environ.get("XLA_FLAGS", ""), jax=jax.__version__,
           jaxlib=getattr(__import__("jaxlib"), "__version__", "?"), x64=True, configs={})
for name in a.configs.split(","):
    fn, sampler, desc = build(name)
    r = dict(description=desc)
    one = jax.jit(fn)
    TH = [jnp.asarray(x) for x in sampler(a.n_serial + 1)]
    t0 = time.perf_counter(); ready(one(TH[0])); r["compile_s"] = time.perf_counter() - t0
    ts = []
    for th in TH[1:]:
        t0 = time.perf_counter(); ready(one(th)); ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    r.update(serial_median_s=float(np.median(ts)), serial_p10_s=float(np.percentile(ts, 10)),
             serial_p90_s=float(np.percentile(ts, 90)))
    vb = jax.jit(jax.vmap(fn))
    for B in batches:
        try:
            X = jnp.asarray(sampler(B))
            t0 = time.perf_counter(); ready(vb(X)); comp = time.perf_counter() - t0
            runs = []
            for _ in range(5):
                t0 = time.perf_counter(); ready(vb(X)); runs.append(time.perf_counter() - t0)
            r[f"batch_{B}_per_wf_s"] = float(np.median(runs)) / B
            r[f"batch_{B}_compile_s"] = comp
        except Exception as e:                                   # out of memory at large batches
            r[f"batch_{B}_per_wf_s"] = None
            r[f"batch_{B}_error"] = type(e).__name__ + ": " + str(e).splitlines()[0][:200]
            break
    res["configs"][name] = r
    best = min([v for k, v in r.items() if k.endswith("_per_wf_s") and v], default=float("nan"))
    print(f"{name:10s} compile {r['compile_s']:6.2f} s | serial median {1e3 * r['serial_median_s']:8.3f} ms "
          f"(p10 {1e3 * r['serial_p10_s']:.3f}, p90 {1e3 * r['serial_p90_s']:.3f}) | best batched {1e3 * best:.4f} ms/wf",
          flush=True)
    json.dump(res, open(a.out, "w"), indent=2)
print("wrote", a.out)
