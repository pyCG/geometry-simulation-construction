# One environment for laptop, cluster and CI. Build from the repository root (the stages read 01, 05 and this folder):
#   docker build -f platform/14_workflow_orchestration/Dockerfile -t wbpipe:0.1.0 .
#   docker run --rm -v "$PWD/platform/14_workflow_orchestration/runs:/phd/platform/14_workflow_orchestration/runs" wbpipe:0.1.0 run ../../config/smoke.yaml
#   docker run --rm -p 8790:8790 -v "$PWD/platform/14_workflow_orchestration/runs:/phd/platform/14_workflow_orchestration/runs" wbpipe:0.1.0 serve runs/smoke --host 0.0.0.0
# On the cluster (no Docker there): apptainer/wbpipe.def is this environment for Apptainer; apptainer/build.sh builds it on
# the cluster from the def, from `docker save` of this image (build with --platform linux/amd64 on Apple Silicon) or from a registry.
# Keep the COPY list and apptainer/wbpipe.def %files equal (tests/test_slurm.py checks it).
FROM python:3.12-slim

# gmsh needs the X and GL client libraries even without a display; latexmk builds the report
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libxi6 \
        latexmk texlive-latex-recommended texlive-latex-extra git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /phd
# the packages the stages call, unchanged
COPY 1_geometry/01_differentiable_geometry/pyproject.toml 1_geometry/01_differentiable_geometry/
COPY 1_geometry/01_differentiable_geometry/waterbomb 1_geometry/01_differentiable_geometry/waterbomb
COPY 2_simulation/05_nonlinear_solver/fesolver 2_simulation/05_nonlinear_solver/fesolver
COPY 2_simulation/05_nonlinear_solver/outputs/module_calibration.py 2_simulation/05_nonlinear_solver/outputs/
# the pipeline
COPY platform/14_workflow_orchestration/pyproject.toml platform/14_workflow_orchestration/
COPY platform/14_workflow_orchestration/wbpipe platform/14_workflow_orchestration/wbpipe
COPY platform/14_workflow_orchestration/config platform/14_workflow_orchestration/config
COPY platform/14_workflow_orchestration/tests platform/14_workflow_orchestration/tests
COPY config config

RUN pip install --no-cache-dir -e 1_geometry/01_differentiable_geometry \
 && pip install --no-cache-dir -e "platform/14_workflow_orchestration[serve,dev]"

WORKDIR /phd/platform/14_workflow_orchestration
ENTRYPOINT ["python", "-m", "wbpipe"]
CMD ["--help"]
