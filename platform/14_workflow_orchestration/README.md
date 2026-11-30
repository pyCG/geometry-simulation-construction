# 14 Workflow orchestration

**Status: Being added**

Runs Geometry → Solver → Optimization → page/report as cached stages: each stage is stamped by its configuration and source hash and recalculated only when they change. One command runs the whole chain (`config/smoke.yaml`), and CI runs it on every push. SLURM executor and Apptainer image for runs on GPU clusters.

**Takes from:** every stage. **Hands on to:** 15 (data of the page).
