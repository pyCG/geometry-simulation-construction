# 07 Surrogates

**Status: Available** for the neural surrogates (`mlsurr`): code and tests in this folder; the tests that need the FE fields
of the M7 runs skip, because that output is not published (counts below). The Gaussian-process surrogate of the F–w curves is
part of the WB-Workflow (`wbpipe.curve_gp`, stage 14) and is the baseline here.

Surrogates trained on FE runs of the in-house solver only (microplane M7, stage 05): no ATENA runs, no linear-elastic or beam
models.

- **L1, Gaussian process** (baseline): the F–w curve of every M7 run reduced to its peak, the principal shapes of the curves
  lined up at their peaks and the part after the peak; one Matérn-5/2 GP per number (one length scale per design variable), a
  GP classifier of the failure type, sampled bands and a split-conformal interval on F_max.
  The GP, the DoE and the FE campaign live in `wbpipe` (stage 14: `curve_gp.py`, `doe.py`, `fw_surrogate.py`,
  `mk_surrogate.py`); `scripts/fe_surrogate_steps.py` uses them one step per notebook cell: DoE projections, fit with k-fold
  cross validation, length scales, prediction of a new design.
- **L2, graph network** on the TET10 mesh, with every roving piece as a node of its own, chain edges along a roving and
  embedding edges to its host element. Encode-process-decode message passing (MeshGraphNets) with a global latent started
  from the design vector; a switch replaces the processor by the `MeshGraphNet` of NVIDIA PhysicsNeMo (same heads, same outputs).
- **L3, U-Net** on the unfolded textile grid (one cell per roving crossing): FiLM conditioning on the design vector, the average
  over the mirror group {e, s_x, s_y, s_x s_y} (exact equivariance of the fields), and a mechanism head with a softmin over the
  failure mechanisms.
- **Training**: split by design, normalisation, the same metrics for the three models (F_max, w_peak, curve error, relative L2
  of the fields), checkpoints readable on any device. One switch for the device (auto = NVIDIA GPU when there is one, else the
  CPU; cuda, mps, cpu) and a bfloat16 forward pass.

**Smoke scale only.** The networks have been trained on the 12 pilot designs of one wbpipe run (8 train, 2 validation, 2 test).
The numbers say whether the path works, not how good the networks are. No accuracy is claimed; the trained networks and their
metrics are not in this repository.

| Part | Where |
|---|---|
| Run folder → one record per design (curve, regenerated TET10 mesh checked against the stored skin, fields, rovings), cached | `mlsurr/fe_data.py` |
| Flat ↔ folded map of the textile layer, one affine map per facet | `mlsurr/unfold.py` |
| Textile grid, input image, fields moved from the skin onto the cells | `mlsurr/grid.py` |
| Mesh graph with roving nodes and embedding edges | `mlsurr/graph.py` |
| Graph network (own / PhysicsNeMo backend), U-Net with mirror-group average and mechanism head | `mlsurr/models.py` |
| Device and mixed-precision switch | `mlsurr/device.py` |
| Split, training, metrics, GP baseline | `mlsurr/train.py` |
| Smoke training of L2 and L3 against the GP | `scripts/run_smoke.py` |
| Curve GP steps on the DoE campaign of the WB-Workflow | `scripts/fe_surrogate_steps.py` (needs `wbpipe`, stage 14) |
| SLURM job and environment for one H100 of CLAIX (c23g): own GraphNet, PhysicsNeMo float32, PhysicsNeMo bfloat16 | `cluster/train_gn.sh`, `cluster/env_claix.sh` |
| Shapes, equivariance, one-batch overfit, device switches, unfolded round trip, checkpoint round trip | `tests/` |

## Run

```bash
cd 3_optimization/07_surrogates
pip install torch numpy scipy scikit-learn matplotlib pytest    # physicsnemo, torch_geometric, torch_scatter: optional backend
pytest -q tests
python scripts/run_smoke.py                                     # needs a wbpipe run with fields (stage 14) or outputs/cache/<run>
python scripts/run_smoke.py --gn-backend physicsnemo --amp --out h100_nemo_amp   # on an NVIDIA GPU
```

`pytest -q tests` on an Apple M1 Pro with PyTorch, without PhysicsNeMo and without a run folder:

```
8 passed, 13 skipped
```

Of the 13 skipped, 11 need the M7 fields of the wbpipe run `pilot_m7` (3 GB of FE output, not published) and 2 need PhysicsNeMo.
Without PyTorch, `test_models.py` and `test_device.py` are not collected and the 7 data tests skip.

`scripts/run_smoke.py` writes `outputs/<out>/` (networks, metrics, figures) and `outputs/cache/<run>/` (records). Both are
output and stay out of the repository.

**Takes from:** 05 (M7 runs: curves, skin fields, roving strains, the FE case), 01 (module geometry for the unfolded textile),
14 (`wbpipe`: run folders, DoE, curve GP, failure classification).
**Hands on to:** 08 (fast objective for the design optimization).
