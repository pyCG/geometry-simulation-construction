# Benchmarks

The raw result files behind the benchmark numbers in this repository, and the scripts that rebuild the tables from them.
Each comparison uses the same case and settings, and each speed-up is stated against the Apple M1 CPU run of that case.
All GPU runs use an NVIDIA H100.

```bash
python benchmarks/make_tables.py              # the two tables of stage 06, from gpu_solver/ and multigpu/
python benchmarks/mesh/make_mesh_tables.py    # the mesh benchmarks, from mesh/
```

| Folder | What | Tables in |
|---|---|---|
| [`gpu_solver/`](gpu_solver) | nonlinear M7 run of the WB1.0 module on the M1 CPU and on one H100, one run per solver setup | [stage 06](../2_simulation/06_gpu_numerical_algorithms) |
| [`multigpu/`](multigpu) | `gpufem` Jacobi-PCG with NCCL on 1, 2 and 4 H100s | [stage 06](../2_simulation/06_gpu_numerical_algorithms) |
| [`mesh/`](mesh) | element quality, verification, convergence and solver cost | [mesh/README.md](mesh/README.md) |

## `gpu_solver/`

- `case/` holds the case JSON; `runs/` holds the CPU run (`M1_CPU_nl_meta.json`) and one folder per H100 run with its
  `nl_meta.json` and log.
- `combos_v10_h100.{json,md}` lists every solver setup with its status, including K05 and the ones not run.
- `placement_v10_h100.{json,md}` gives the CPU and GPU time of each phase of the profiled run P1, which decides where each
  phase runs.
- `combos.py` and `cluster/job_gpu_h100.sh` are the setup list and the SLURM job.

P1 is a profiling run, not a benchmark time. P2 keeps the M7 law on the CPU (0h03m23s) and is not in the stage 06 table.

A run's solve time is `seconds - record_seconds` in its `nl_meta.json`, which leaves out the time spent recording steps.
The peak is the largest force over the steps in equilibrium (relative residual ≤ `analysis.tol` = 0.05). Over those steps
the force of every run is within a relative 3e-05 of D1; the CPU run has the largest gap.

## `multigpu/`

`m3_multigpu_h100.csv` has every row of the run, `mgpu_5976588.txt` the job log, and `job_multigpu_h100.sh` the SLURM job,
which runs [`bench_multigpu.py`](../2_simulation/06_gpu_numerical_algorithms/gpufem/benchmarks/bench_multigpu.py). The CSV
column `pct_of_6400GBs_per_gpu` is a share of 6.425e12 B/s, a bandwidth measured on a B200, not of the H100's own bandwidth.

## Where the stage 06 numbers come from

| Number | File | Field |
|---|---|---|
| elements, unknowns, load steps | `gpu_solver/runs/M1_CPU_nl_meta.json` | `elements`, `dofs`, `n_steps` |
| Newton iterations, peak force | `gpu_solver/runs/*/nl_meta.json` | sum of `curve.iters`; max of `curve.F` where `curve.resid` ≤ `analysis.tol` |
| run times | the same files | 829.59 s (CPU), 150.21 (D1), 326.23 (D2), 217.16 (K01), 220.91 (K03), 111.07 s (P3) |
| K05 failure | `gpu_solver/combos_v10_h100.json` | `status`: PCG with SA-AMG hit the 1000-iteration limit |
| multi-GPU table | `multigpu/m3_multigpu_h100.csv` | rows `strong,160x160x160,…,pcg` and `weak,…,pcg` |

The CPU reference ran on 23 Nov 2026 and the H100 runs on 24 Nov 2026 (`started` in each `nl_meta.json`).
