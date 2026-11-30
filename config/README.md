# Configurations

`smoke.yaml` runs the whole chain of stage 14 on six designs with the linear solver and a coarse mesh (l_e 35 mm). It takes
0h00m37s on an Apple M1 Pro. From the repository root:

```bash
python -m wbpipe run config/smoke.yaml     # output in platform/14_workflow_orchestration/runs/smoke/
```

The other configurations (the M7 pilot, the tailored mesh, the pilot on a Slurm cluster) are in
[`platform/14_workflow_orchestration/config/`](../platform/14_workflow_orchestration/config).
