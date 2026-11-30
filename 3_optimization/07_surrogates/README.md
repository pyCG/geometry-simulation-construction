# 07 Surrogates

Fast models that predict how a folded module behaves, trained on runs of the in-house FE solver (microplane M7, stage 05).
They are meant to stand in for the FE solver inside the design optimization of stage 08. Only M7 runs are used, no ATENA
runs and no linear-elastic or beam models.

There are three models:

- **Gaussian process** (the baseline): one GP per number that describes the force-deflection (F-w) curve, such as the peak
  force F_max, plus a classifier for the failure type. It lives in `wbpipe` (stage 14, `curve_gp.py`).
- **Graph network** on the TET10 mesh, with every piece of roving as a node of its own. A switch swaps in the
  `MeshGraphNet` of NVIDIA PhysicsNeMo.
- **U-Net** on the textile layer unfolded flat, one grid cell per roving crossing. Its output is averaged over the mirror
  symmetries of the module, so the predicted fields keep those symmetries exactly.

All three use the same split by design and the same metrics.

## What's in here

| File | What it does |
|---|---|
| `mlsurr/fe_data.py` | Reads a wbpipe run folder into one cached record per design (curve, mesh, fields, rovings) |
| `mlsurr/unfold.py`, `mlsurr/grid.py` | Unfold the textile layer and move the FE fields onto its grid |
| `mlsurr/graph.py` | Mesh graph with the roving nodes |
| `mlsurr/models.py` | Graph network and U-Net |
| `mlsurr/train.py`, `mlsurr/device.py` | Split, training, metrics, GP baseline; device choice (auto, cuda, mps, cpu) and bfloat16 |
| `scripts/run_smoke.py` | Trains the graph network and the U-Net on a small run and compares them with the GP |
| `scripts/fe_surrogate_steps.py` | The GP fit step by step on the DoE of stage 14 |
| `cluster/train_gn.sh` | SLURM job for one H100 on CLAIX |

## Run it

```bash
cd 3_optimization/07_surrogates
pip install torch numpy scipy scikit-learn matplotlib pytest    # physicsnemo, torch_geometric, torch_scatter: optional backend
pytest -q tests
python scripts/run_smoke.py                                     # needs a wbpipe run with fields (stage 14) or outputs/cache/<run>
python scripts/run_smoke.py --gn-backend physicsnemo --amp --out h100_nemo_amp   # on an NVIDIA GPU
```

`run_smoke.py` writes networks, metrics and figures to `outputs/`, which is not tracked.

## Limitations

- The networks have only been trained at smoke scale: the 12 pilot designs of one wbpipe run (8 train, 2 validation,
  2 test). This shows the code works end to end. It says nothing about accuracy, and I claim none. The trained networks and
  their metrics are not in the repository.
- On an Apple M1 Pro with PyTorch, without PhysicsNeMo and without a run folder, the tests give `8 passed, 13 skipped`.
  11 of the skipped tests need the M7 fields of the run `pilot_m7` (3 GB of FE output, not published) and 2 need PhysicsNeMo.
