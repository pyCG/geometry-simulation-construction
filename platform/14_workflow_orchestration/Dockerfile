# One environment for laptop, cluster and CI. Build from PhD/ (the stages read 01, 10 and 12):
#   docker build -f 14_Production/Dockerfile -t wbpipe:0.1.0 .
#   docker run --rm -v "$PWD/14_Production/runs:/phd/14_Production/runs" wbpipe:0.1.0 run config/smoke.yaml
#   docker run --rm -p 8790:8790 -v "$PWD/14_Production/runs:/phd/14_Production/runs" wbpipe:0.1.0 serve runs/smoke --host 0.0.0.0
# On the cluster (no Docker there): apptainer/wbpipe.def is this environment for Apptainer; apptainer/build.sh builds it on
# CLAIX from the def, from `docker save` of this image (build with --platform linux/amd64 on Apple Silicon) or from a registry.
# Keep the COPY list and apptainer/wbpipe.def %files equal (tests/test_slurm.py checks it).
FROM python:3.12-slim

# gmsh needs the X and GL client libraries even without a display; latexmk builds the report
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libxi6 \
        latexmk texlive-latex-recommended texlive-latex-extra git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /phd
# the thesis packages the stages call, unchanged
COPY 01_Symmetric_Waterbomb/pyproject.toml 01_Symmetric_Waterbomb/
COPY 01_Symmetric_Waterbomb/waterbomb 01_Symmetric_Waterbomb/waterbomb
COPY 10_Modeling/fesolver 10_Modeling/fesolver
COPY 10_Modeling/outputs/module_calibration.py 10_Modeling/outputs/material_equivalence.json \
     10_Modeling/outputs/module_calibration_m7.json 10_Modeling/outputs/point_identification.json 10_Modeling/outputs/
COPY 12_MDO/scripts/0000_MAIN_CONTROL.py 12_MDO/scripts/
# the pipeline
COPY 14_Production/pyproject.toml 14_Production/
COPY 14_Production/wbpipe 14_Production/wbpipe
COPY 14_Production/config 14_Production/config
COPY 14_Production/tests 14_Production/tests

RUN pip install --no-cache-dir -e 01_Symmetric_Waterbomb \
 && pip install --no-cache-dir -e "14_Production[serve,dev]"

WORKDIR /phd/14_Production
ENTRYPOINT ["python", "-m", "wbpipe"]
CMD ["--help"]
