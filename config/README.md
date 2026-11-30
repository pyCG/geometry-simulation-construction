# Configurations

`smoke.yaml`: the whole chain of stage 14 on six designs, linear solver, coarse mesh (l_e 35 mm), 0h00m37s on an Apple M1 Pro.
From the repository root: `python -m wbpipe run config/smoke.yaml` (output in `platform/14_workflow_orchestration/runs/smoke/`).

The other configurations (the M7 pilot, the tailored mesh, the pilot on a Slurm cluster) are in
`platform/14_workflow_orchestration/config/`.
