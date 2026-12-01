#!/usr/bin/env python
"""Generate COLAB_generator_benchmark.ipynb: the unified waveform-generator benchmark (referee 1 comment 4,
referee 2 minor comments 1-2) and the bilby likelihood timings on the same host (the "same machine" entries of
Table 4). Install / sub-repo / self-check cells come from the profiling notebook's source notebook.

    python build_notebook.py
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "gw150914_mlgw_bbh" / "COLAB_GW150914_mlgw_bbh_LVKpriors_HM.ipynb"
OUT = HERE / "COLAB_generator_benchmark.ipynb"
BRANCH = "py312_modern_jax"
RAW = f"https://raw.githubusercontent.com/saulo-albuquerque-phys/GWgpu-jax/{BRANCH}/examples/referee_response"

src = json.load(open(SRC))["cells"]
S = lambda c: "".join(c["source"])


def find(pred, kind="code"):
    hits = [c for c in src if c["cell_type"] == kind and pred(S(c))]
    assert len(hits) == 1, (pred, len(hits))
    return copy.deepcopy(hits[0])


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


c_install = find(lambda s: "gwjax_constraints.txt" in s and "pip install" in s)
c_sub = find(lambda s: "MLGW-JAX.git" in s)
c_check = find(lambda s: s.startswith("# Waveform self-check:"))

cells = [
    md("""
# Unified benchmark of the waveform generators, and Bilby likelihood timings on the same host

Referee 1 (comment 4) and referee 2 (minor comments 1-2): **mlgw-jax** and **mlgw-bns-jax** timed in one
software environment (this Colab VM, one JAX version, double precision), on its A100 and on its host CPU,
with the thread count fixed explicitly, plus JIT compile times:

* `bbh_td_hm`, `bbh_fd_hm`: mlgw-jax, 7 modes, 10 s at 8192 Hz, time and frequency domain (Fig. 4)
* `bbh_td_22`, `bbh_fd_22`, `xas_fd`: mlgw-jax (2,2) and ripple IMRPhenomXAS, 10 s at 2048 Hz (Fig. 5)
* `bns_fd`: mlgw-bns-jax, 4 s at 2048 Hz, 20-1024 Hz (Fig. 7)

Then the **Bilby** likelihoods of the two reference analyses (GW150914: SEOBNRv5HM (2,2), full band;
GW170817: TEOBResumSPA with relative binning) are timed on one core of the **same host CPU**, so that every
entry of Table 4 comes from one machine.

Needs the GW170817 frozen data on Drive (`MyDrive/gwjax_referee/gw170817_data/data_gwtc1/`, as for the
profiling notebook). Results go to `MyDrive/gwjax_referee/generator_benchmark/<timestamp>/`.

**Order:** run the install cell, restart the session, then run everything from the top (about 1.5 h, most of it
in the 1-core CPU pass and the Bilby install).
"""),
    md("## 1. Install"), c_install, c_sub, c_check,
    md("## 2. Scripts, inputs and machine"),
    code(f'''
import os, json, subprocess, datetime, urllib.request
from pathlib import Path
RAW = "{RAW}"
WORK = Path("/content/genbench"); WORK.mkdir(exist_ok=True)
for rel in ("generator_benchmark/bench_generators.py",
            "gw150914_mlgw_bbh/run_bilby_gw150914.py",
            "gw170817_mlgw_bns/run_bilby_gw170817.py", "gw170817_mlgw_bns/teobresumspa_source.py",
            *[f"gw150914_mlgw_bbh/data_lvk_welch/{{n}}" for n in ("metadata.json", "frequency_array.npy", "H1_psd.npy",
                                                               "H1_strain_fd.npy", "L1_psd.npy", "L1_strain_fd.npy")]):
    dst = WORK / rel; dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{{RAW}}/{{rel}}", dst)

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
GW170817_DATA = "/content/drive/MyDrive/gwjax_referee/gw170817_data/data_gwtc1"
assert Path(GW170817_DATA, "metadata.json").exists(), f"copy data_gwtc1/ to {{GW170817_DATA}} first"
OUT_DIR = f"/content/drive/MyDrive/gwjax_referee/generator_benchmark/{{datetime.datetime.now():%Y%m%d_%H%M%S}}"
os.makedirs(OUT_DIR, exist_ok=True)

N_CPU = len(os.sched_getaffinity(0))
machine = dict(gpu=subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip(),
               cpu=next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               cpu_cores=N_CPU, ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1))
json.dump(machine, open(f"{{OUT_DIR}}/machine.json", "w"), indent=2)
print(machine); print("results ->", OUT_DIR)
FILTER = 'grep -vE "features_spec|ListWrapper|keras|^ *$|oneDNN|cuda_|TF-TRT|tensorflow|Warning"'
'''),
    md("""
## 3. GPU

Serial latency (500 single calls) and per-waveform time of `vmap` batches of 10 to 10^5 (larger batches stop
at the first out-of-memory error).
"""),
    code('''
!cd {WORK} && python -u generator_benchmark/bench_generators.py --device gpu --out {OUT_DIR}/gpu.json 2>&1 | {FILTER}
'''),
    md("""
## 4. Host CPU: one core and all cores

`taskset` restricts the process to the first N cores; with one core the script also turns off XLA's
intra-op thread pool. Serial latency over 500 calls and `vmap` batches of 10, 100 and 1000.
"""),
    code('''
!cd {WORK} && CUDA_VISIBLE_DEVICES="" taskset -c 0 python -u generator_benchmark/bench_generators.py --threads 1 \\
    --out {OUT_DIR}/cpu_1core.json 2>&1 | {FILTER}
!cd {WORK} && CUDA_VISIBLE_DEVICES="" taskset -c 0-{N_CPU-1} python -u generator_benchmark/bench_generators.py --threads all \\
    --out {OUT_DIR}/cpu_{N_CPU}cores.json 2>&1 | {FILTER}
'''),
    md("""
## 5. Bilby likelihoods on one core of the same host

Bilby, LALSuite, pySEOBNR and TEOBResumS go into a separate virtual environment, so the JAX installation
above is untouched. Each benchmark draws points from the prior of the reference analysis and times the
likelihood on one core (`taskset -c 0`): 20 SEOBNRv5HM (2,2) full-band evaluations for GW150914, and 200
relative-binning (plus 20 full-band) TEOBResumSPA evaluations for GW170817.
"""),
    code('''
!apt-get -qq install -y libgsl-dev > /dev/null
!python -m venv /content/bilbyenv && /content/bilbyenv/bin/pip -q install "bilby==2.8.2" lalsuite pyseobnr teobresums
!/content/bilbyenv/bin/python -c "import bilby, lalsimulation, pyseobnr, EOBRun_module; print('bilby', bilby.__version__, '| pyseobnr', pyseobnr.__version__)"
'''),
    code('''
!cd {WORK}/gw150914_mlgw_bbh && taskset -c 0 /content/bilbyenv/bin/python run_bilby_gw150914.py --approximant SEOBNRv5HM \\
    --benchmark 20 --data {WORK}/gw150914_mlgw_bbh/data_lvk_welch --outdir {OUT_DIR}/bilby_gw150914 2>&1 | tail -12
!cd {WORK}/gw170817_mlgw_bns && taskset -c 0 /content/bilbyenv/bin/python run_bilby_gw170817.py --benchmark 200 \\
    --data {GW170817_DATA} --outdir {OUT_DIR}/bilby_gw170817 2>&1 | tail -20
'''),
    md("## 6. Summary"),
    code('''
import json, glob
rows = []
for f in sorted(glob.glob(f"{OUT_DIR}/*.json")):
    if f.endswith("machine.json"):
        continue
    d = json.load(open(f))
    for k, r in d["configs"].items():
        best = min([v for kk, v in r.items() if kk.endswith("_per_wf_s") and v] or [float("nan")])
        rows.append((Path(f).stem, k, r["compile_s"], 1e3 * r["serial_median_s"], 1e3 * best))
print(f"{'device':14s} {'config':10s} {'compile [s]':>11s} {'serial median [ms]':>19s} {'best batched [ms/wf]':>21s}")
for r in rows:
    print(f"{r[0]:14s} {r[1]:10s} {r[2]:11.2f} {r[3]:19.3f} {r[4]:21.5f}")
for f in sorted(glob.glob(f"{OUT_DIR}/bilby_*/timing_benchmark.json")):
    print(f, json.load(open(f)))
print("\\nall results in", OUT_DIR)
'''),
]
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
nb = json.load(open(SRC)); nb["cells"] = cells
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print(f"wrote {OUT.name}: {len(cells)} cells")
