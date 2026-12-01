#!/usr/bin/env python
"""Serial CPU latency of the original mlgw-bns and of mlgw-bns-jax, single-threaded, in the configuration of
Sec. III.2.B (referee 2, minor comment 1): 4 s at 2048 Hz (20-1024 Hz, 4017 frequencies), M in [2.4, 3.1],
q in [0.5, 1], chi in [-0.5, 0.5], Lambda in [5, 5000], d in [20, 120] Mpc, cos(iota) in [-1, 1].
Both codes are called on the same parameters, alternating, with inputs pre-built; JAX is JIT-compiled and its
compilation time reported separately. A 64-frequency grid is also timed for reference.

mlgw-bns requires Python <= 3.10, hence its own environment (venv_perf39: mlgw-bns 0.12.1, jax 0.4.30).

    venv_perf39/bin/python bench_bns_baseline.py --out bns_baseline_1thread.json
"""
import argparse
import importlib.util
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["JAX_PLATFORMS"] = "cpu"
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

BASE = Path(__file__).resolve().parents[3] / "gwgpu_jax/mlgw_jax/mlgw_bns_jax"
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != BASE]
import mlgw_bns  # noqa: E402

spec = importlib.util.spec_from_file_location("jip", BASE / "jax_import_n_predict.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
predict = jax.jit(mod.load_predict(str(BASE / "mlgw_bns_jax_model.h5")))
model = mlgw_bns.Model.default()

rng = np.random.default_rng(a.seed)
res = dict(platform=platform.platform(), processor=platform.processor(), threads=1, jax=jax.__version__,
           mlgw_bns=getattr(mlgw_bns, "__version__", "0.12.1"), n=a.n, grids={})
for label, freqs in (("4s_2048Hz_20-1024Hz", np.arange(20.0, 1024.0 + 1e-9, 0.25)),
                     ("64_freqs_23-1500Hz", np.linspace(23.0, 1500.0, 64))):
    fj = jnp.asarray(freqs)
    rows = []
    for _ in range(a.n):
        q = rng.uniform(0.5, 1.0)
        rows.append(dict(q=1 / q, l1=rng.uniform(5, 5000), l2=rng.uniform(5, 5000), c1=rng.uniform(-.5, .5),
                         c2=rng.uniform(-.5, .5), mt=rng.uniform(2.4, 3.1), d=rng.uniform(20, 120),
                         inc=np.arccos(rng.uniform(-1, 1))))
    PJ = [(jnp.array([r["q"], r["l1"], r["l2"], r["c1"], r["c2"]]), jnp.array(r["mt"]), jnp.array(r["d"]),
           jnp.array(r["inc"])) for r in rows]
    PO = [mlgw_bns.ParametersWithExtrinsic(mass_ratio=r["q"], lambda_1=r["l1"], lambda_2=r["l2"], chi_1=r["c1"],
                                           chi_2=r["c2"], distance_mpc=r["d"], inclination=r["inc"],
                                           total_mass=r["mt"]) for r in rows]
    t0 = time.perf_counter()
    jax.block_until_ready(predict(PJ[0][0], fj, total_mass=PJ[0][1], distance_mpc=PJ[0][2], inclination=PJ[0][3]))
    compile_s = time.perf_counter() - t0
    model.predict(freqs, PO[0])
    tj, to = [], []
    for pj, po in zip(PJ, PO):
        t0 = time.perf_counter()
        jax.block_until_ready(predict(pj[0], fj, total_mass=pj[1], distance_mpc=pj[2], inclination=pj[3]))
        tj.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); model.predict(freqs, po); to.append(time.perf_counter() - t0)
    tj, to = np.array(tj), np.array(to)
    res["grids"][label] = dict(n_freqs=int(freqs.size), jax_compile_s=compile_s,
                               jax_median_s=float(np.median(tj)), orig_median_s=float(np.median(to)),
                               jax_p10_p90_s=[float(np.percentile(tj, 10)), float(np.percentile(tj, 90))],
                               orig_p10_p90_s=[float(np.percentile(to, 10)), float(np.percentile(to, 90))],
                               median_speedup=float(np.median(to) / np.median(tj)))
    np.savez(Path(a.out).with_suffix(f".{label}.npz"), jax=tj, orig=to)
    g = res["grids"][label]
    print(f"{label:22s} ({g['n_freqs']} freqs): mlgw-bns {1e3 * g['orig_median_s']:.3f} ms, mlgw-bns-jax "
          f"{1e3 * g['jax_median_s']:.3f} ms (compile {g['jax_compile_s']:.1f} s), ratio {g['median_speedup']:.2f}",
          flush=True)
json.dump(res, open(a.out, "w"), indent=2)
print("wrote", a.out)
