# Benchmarks

**Status: Available.** The raw result files behind every benchmark number of this repository, and the scripts that rebuild the
tables from them. Every comparison uses the same case and settings, states times as `0h00m00s`, and gives each speed-up against
the Apple M1 CPU run of that case. All GPU runs use an NVIDIA H100.

```bash
python benchmarks/make_tables.py              # the two tables of stage 06, from gpu_solver/ and multigpu/
python benchmarks/mesh/make_mesh_tables.py    # the mesh benchmarks, from mesh/
```

| Folder | What | Tables in |
|---|---|---|
| [`gpu_solver/`](gpu_solver) | WB1.0 module, nonlinear M7 run on the M1 CPU and on one H100 with each linear-solver combination | [stage 06](../2_simulation/06_gpu_numerical_algorithms) |
| [`multigpu/`](multigpu) | gpufem Jacobi-PCG with NCCL on 1, 2, 4 H100: strong and weak scaling | [stage 06](../2_simulation/06_gpu_numerical_algorithms) |
| [`mesh/`](mesh) | element quality, wedge tips, element verification, linear convergence and GCI, solver impact, geometry-to-solution times | [mesh/README.md](mesh/README.md) |

## CPU and GPU solvers on the same case (`gpu_solver/`)

| File | What |
|---|---|
| `case/WB1.0_module_Hex20R_M7_fast_nl_case.json` | the case: WB1.0 module, swept Hex20R 20 mm, microplane M7, 30 steps to w = 12 mm |
| `runs/M1_CPU_nl_meta.json` | the CPU run: Apple M1 Pro, CHOLMOD (`FE_LINSOLVE=direct`) |
| `runs/H100_<id>/nl_meta.json`, `log.txt` | the H100 runs D1, D2, K01, K03 and the placement runs P1 (profiled, not a benchmark time), P2 (M7 law on the CPU), P3 (rovings on the GPU); one job, one node |
| `combos_v10_h100.{json,md}` | every combination id with its status, incl. K05 (failed in step 1, no run files) and the ones not run |
| `placement_v10_h100.{json,md}` | CPU against GPU time of every phase of the profiled run P1, and the placement it decides |
| `combos.py` | the combination list, the job steps and the collection of the table (`list` runs here; `steps` writes runs for `python -m wbpipe record`, which arrives with stage 14) |
| `cluster/job_gpu_h100.sh` | the SLURM job (site details as placeholders) |

Solve time of a run = `seconds - record_seconds` of its `nl_meta.json` (the step recorder of the workflow is left out), as in
`combos.py collect`. Peak = the largest force of the steps in equilibrium (relative residual ≤ `analysis.tol` = 0.05). P2, not in
the stage 06 table: 203.15 s = 0h03m23s.

## Multi-GPU scaling (`multigpu/`)

| File | What |
|---|---|
| `m3_multigpu_h100.csv` | every row: strong 128³ and 160³ Hex8 cells, weak 96³ cells per GPU, Jacobi-PCG and pipelined CG, 1, 2, 4 GPUs |
| `mgpu_5976588.txt` | the job log (node and partition names removed) |
| `job_multigpu_h100.sh` | the SLURM job (site details as placeholders); the benchmark is `../2_simulation/06_gpu_numerical_algorithms/gpufem/benchmarks/bench_multigpu.py` |

The column `pct_of_6400GBs_per_gpu` of the CSV is the achieved bandwidth as a share of `BW_MEASURED` = 6.425e12 B/s in
`bench_multigpu.py`, a saxpy bandwidth measured on a B200 (`roofline_m3.py`); it is not a share of the H100's own bandwidth.

## Where each number of stage 06 comes from

| Claim | File | Field |
|---|---|---|
| 6,616 elements, 111,339 unknowns, 30 load steps, Hex20R 20 mm | `gpu_solver/runs/M1_CPU_nl_meta.json` | `elements`, `dofs`, `n_steps`, `l_e`, `solver_text` |
| 401 Newton iterations, peak 28.56 kN (at w 8.8 mm), every run | `gpu_solver/runs/*/nl_meta.json` | sum of `curve.iters`; max of `curve.F` where `curve.resid` ≤ `analysis.tol` |
| same curve | same files | largest relative difference of F from D1 over the steps in equilibrium: CPU 3e-05, D2 1.3e-06, K01 and K03 6.1e-08, P3 8.5e-13 |
| CPU 0h13m50s | `gpu_solver/runs/M1_CPU_nl_meta.json` | 829.59 s |
| D1 0h02m30s 5.5×, D2 0h05m26s 2.5×, K01 0h03m37s 3.8×, K03 0h03m41s 3.8×, P3 0h01m51s 7.5× | `gpu_solver/runs/H100_<id>/nl_meta.json` | 150.21, 326.23, 217.16, 220.91, 111.07 s |
| K05 failed in step 1 | `gpu_solver/combos_v10_h100.json` | `status`: PCG + SA-AMG reached maxiter (1000) |
| strong 12,442,080 unknowns: 905 iterations; 6.6, 3.4, 1.7 s; efficiency 1.00, 0.96, 0.96; 4 GPUs 3.8× one | `multigpu/m3_multigpu_h100.csv` | rows `strong,160x160x160,…,pcg` |
| weak 2,709,792 per GPU: 543 and 987 iterations; 0.8 and 1.6 s; efficiency 1.00, 0.97 (per iteration) | `multigpu/m3_multigpu_h100.csv` | rows `weak,…,pcg`, GPUs 1 and 4 |

## Cluster jobs behind the files

Summary of the project's job ledger (the ledger itself stays private):

| Job | GPUs | What | Result (ledger) |
|---|---|---|---|
| 5981541 | 1 H100 | CUDA tests of the GPU path, then D1, D2, K01, K03, K05, P1, P2, P3 of the WB1.0 module one after the other, each capped at 3x the D1 time | done in 0h30m37s, CUDA tests 66 passed + 1 xfail; the runs of `gpu_solver/runs/` |
| 5976588 | 4 H100 of one node | `bench_multigpu.py --gpus 1 2 4` | done; `multigpu/`, job run time 13 min 24 s in its log |

The CPU reference ran on the Apple M1 Pro on 23 Nov 2026, the H100 runs on 24 Nov 2026 (`started` in each `nl_meta.json`).
