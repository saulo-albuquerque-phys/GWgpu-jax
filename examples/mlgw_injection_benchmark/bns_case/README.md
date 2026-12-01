# mlgw_bns vs bilby — golden BNS injection benchmark

The BNS counterpart to `../bbh_case/`. gwjax recovers with `mlgw_bns_jax`
(a surrogate of TEOBResumS — see `gwgpu_jax/mlgw_jax/mlgw_bns_jax/README.md`)
through the tc/phi_c-marginalised reduced-basis (RB) likelihood already
validated in the real-GW170817 notebook; bilby recovers with LAL
`TEOBResumS` — the same physical model mlgw_bns_jax is a surrogate of
(verified locally: implemented as a native TD approximant in this
LALSimulation build), with matching `time_marginalization=True,
phase_marginalization=True`. Same design intent as `../bbh_case/`: both
sides use the same underlying physical waveform model, so any
posterior/evidence disagreement is attributable to the mlgw surrogate or the
pipeline.

## The injection (`generate_injection.py`)

A "golden" BNS injection — clean, well-constrained, inside the real-GW170817
notebook's narrow trained `mc` box, deliberately *not* GW170817's own
near-edge-on configuration (that distance-inclination degeneracy is already
characterised in memory `mlgw-bns-distance-degeneracy-not-bug` / a zero-noise
injection proof; a golden validation case here should be unimodal instead):

* `mc = 1.1975 M☉, q = 0.85` (→ m1≈1.493, m2≈1.269 M☉), `chi_1=0.02,
  chi_2=-0.01`, `lambda_1=400, lambda_2=450` (typical ~1.4 M☉ NS tidal values)
* `distance = 12.3 Mpc` (tuned for network SNR ≈ 30 on H1+L1+V1, O4-design
  PSD — much closer than GW170817's ~40 Mpc because `inclination=1.0 rad`
  here is less favourably oriented than GW170817's near-edge-on ~2.545 rad)
* `inclination = 1.0 rad`, sky position reused from GW170817/NGC4993 for
  continuity (`ra=3.44616, dec=-0.408084`), `psi=0.0, phi_c=0.0` (0 is also
  required for the RB fiducial's Bessel-identity marginalization — see below)
* 128 s @ 4096 Hz, 23–1500 Hz, H1+L1+V1, one fixed-seed (5678) Gaussian noise
  draw colored by the default aLIGO/AdV design PSD (not zero-noise)
* `tc` centered at `0.95×duration = 121.6 s` (the real-data notebook's `tc`
  convention / `TC0`), GPS epoch is an arbitrary GW170817-era placeholder

Run `python generate_injection.py` (`--distance`, `--seed` overridable) to
(re)freeze `data/` + `metadata.json`. Watch the printed SNR and triangulation
numbers before trusting a re-generated injection.

### Ripplegw triangulation check

Cross-checks the mlgw_bns injection against an independent ripplegw
`IMRPhenomD_NRTidalv2` waveform (point-particle + tidal, `use_lambda_tildes=
False` so raw `lambda_1, lambda_2` are used directly) at the same
parameters, with a small time-and-phase-maximized overlap scan (mlgw_bns's
FD generator uses the standard tc=0-at-projection convention with no
TD-grid indirection, unlike mlgw_bbh, so only a narrow robustness scan is
needed — a genuine ~2.9 ms offset was found and is harmless/expected, not a
bug). Result: overlap ≈0.9998 (mismatch ≈2×10⁻⁴–1×10⁻⁴ across H1/L1/V1) —
excellent agreement, consistent with TEOBResumS and IMRPhenomD_NRTidalv2
being very close waveform families at these masses. ripple is independently
validated to agree with LAL to ~1e-9 (`frozen_benchmark/README.md`), so this
triangulates three implementations (mlgw / ripple / LAL) rather than two.

## Matched configuration

| | bilby (blue) | gwjax (red) |
|---|---|---|
| waveform | LAL `TEOBResumS`, f_ref = 23 | `mlgw_bns_jax` (TEOBResumS surrogate) |
| likelihood | full GW transient, `time_marginalization=True, phase_marginalization=True` | RB tc/phi_c-analytically-marginalised (`build_rb_likelihood_tc_phi_marg`) |
| live points | nlive = 2000 | num_live = 2000 |
| walk | naccept = 80 | n_target = 80, max_mcmc = 1500 |
| termination | dlogz = 0.1 | log_dlogz_target = -3 |
| priors | `mc∈inj±0.005, q∈[0.6,1]`, `chi_1,chi_2∈[-0.15,0.15]`, `lambda_1,lambda_2∈[5,1200]`, `d_L∝d²∈[1,30]`, `sinθ_JN, cosδ`, `t∈trigger±1ms` | identical |
| free parameters | 11 (mc, q, chi_1, chi_2, lambda_1, lambda_2, distance, inclination, psi, ra, dec) — tc, phi_c marginalised | identical |

**Why `geocent_time` is narrow (±1 ms, not bilby's usual ±0.1 s):** gwjax's
RB likelihood marginalises tc over a deliberately narrow `TC_GRID` (±1 ms,
validated to ~0.01 nats vs brute force in the real-data notebook — the tc
posterior is ~20 µs wide at this SNR). Marginalizing bilby's `geocent_time`
over a much wider flat prior would shift bilby's evidence by
`~log(window_ratio)` purely from prior normalization, not from any real
pipeline difference — so the windows are matched here for a fair `ΔlogBF`
comparison.

## How to run

**GPU side** (Colab): open `COLAB_run_gwjax_bns.ipynb`, run all. It expects
`data/` (this dir, ~20 MB) uploaded to your Google Drive at
`MyDrive/mlgw_injection_benchmark/bns_case/data/` first — see the notebook's
cell 3 markdown; it checksum-verifies against `metadata.json` before
sampling. Or locally/cluster: `python run_gwjax_bns.py` (needs
gwgpu_jax[mlgw] + the acceptance-walk kernel —
`bash ../../../scripts/fetch_acceptance_walk_kernel.sh` first). Local smoke
test (validates the pipeline, not convergence — also lower `--n-bins` to
keep RB setup fast):

    python run_gwjax_bns.py --nlive 50 --n-target 10 --max-mcmc 100 \
        --num-delete 10 --max-iters 20 --num-posterior 50 --n-bins 200 \
        --outdir /tmp/smoke

**CPU side** (IGWN/LDG cluster strongly recommended):

    ssh albert.einstein@ldas-grid.ligo.caltech.edu
    git clone -b pp_test_investigation https://github.com/saulo-albuquerque-phys/GWgpu-jax.git
    cd GWgpu-jax/examples/mlgw_injection_benchmark/bns_case
    # edit accounting_group / accounting_group_user in run_bilby_bns.sub
    condor_submit run_bilby_bns.sub

or interactively: `bash run_bilby_bns.sh 16`. `run_bilby_bns.py` preflights
`TEOBResumS` waveform generation before starting dynesty and fails with an
actionable message if it's unavailable in the local LALSimulation build.
Measured locally: a single TD `TEOBResumS` call over this 128 s / 23 Hz-f_min
segment costs ~0.6–0.9 s (vs the BBH case's FD `SEOBNRv5_ROM`, effectively
instant) — a full `nlive=2000` run needs many thousands of such calls to
reach `dlogz<0.1` convergence, so budget cluster wall time accordingly (this
is exactly the kind of run condor's checkpointing is for). For a fast,
*bounded* local check instead of a full convergence run, use `--maxiter N`
(dynesty's usual `dlogz` termination doesn't shrink just because `--nlive`
is small, so an "uncapped smoke test" can still run for a long time):

    python run_bilby_bns.py --nlive 20 --naccept 5 --maxiter 5 \
        --npool 4 --outdir /tmp/smoke

**Overlay**:

    python make_comparison_plot.py \
        --gwjax gwjax_bns_case \
        --bilby bilby_bns_case/bns_case_result.json \
        --out   bns_case_comparison.png

## What "success" looks like

Same bar as `../bbh_case/`: posteriors visually consistent (11 shared
parameters, tc/phi_c excluded on both sides), `ΔlogBF` within ~combined
logZ error bars, no railed/degenerate columns.
