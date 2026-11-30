#!/usr/bin/zsh
# Build the Apptainer image of the pipeline ON THE CLUSTER (macOS cannot build Apptainer images; Apple Silicon also gives arm64,
# the cluster is x86_64). Run from the repository root on the cluster after the tree is synced (transfer.sh of a batch, step 1):
#
#   cd $WORK/geometry-simulation-construction && zsh platform/14_workflow_orchestration/apptainer/build.sh [def|archive <file.tar>|registry <image ref>]
#
#   def       (default) from apptainer/wbpipe.def: the same environment as the Dockerfile, built unprivileged
#             (Apptainer >= 1.1, user namespaces / --fakeroot; if the login node refuses, run this inside a short batch job)
#   archive   from a Docker archive: on a machine with Docker, from the repository root:
#               docker buildx build --platform linux/amd64 -f platform/14_workflow_orchestration/Dockerfile -t wbpipe:0.1.0 --load .
#               docker save wbpipe:0.1.0 -o wbpipe_0.1.0.tar
#               rsync -az wbpipe_0.1.0.tar cluster-copy:'$WORK/wbpipe/'      # cluster-copy: the ~/.ssh/config alias of the transfer node
#   registry  from a registry the CI pushed to, e.g. docker://ghcr.io/<owner>/wbpipe:0.1.0 (apptainer remote login first if private)
#
# Images on the work file system ($WORK), not in $HOME; the build cache and temp files too.
set -e
VERSION=0.1.0
WF=platform/14_workflow_orchestration
OUT=${WBPIPE_IMAGE_DIR:-$WORK/wbpipe}
SIF=$OUT/wbpipe_$VERSION.sif
mkdir -p $OUT $WORK/apptainer/cache $WORK/apptainer/tmp
export APPTAINER_CACHEDIR=$WORK/apptainer/cache APPTAINER_TMPDIR=$WORK/apptainer/tmp
[[ -f $WF/apptainer/wbpipe.def ]] || { echo "run from the repository root (the folder with $WF)"; exit 2 }
case ${1:-def} in
  def)      apptainer build --fakeroot $SIF $WF/apptainer/wbpipe.def || apptainer build $SIF $WF/apptainer/wbpipe.def ;;
  archive)  apptainer build $SIF docker-archive://${2:?the .tar of docker save} ;;
  registry) apptainer build $SIF docker://${2:?e.g. ghcr.io/<owner>/wbpipe:$VERSION} ;;
  *)        echo "usage: build.sh [def|archive <tar>|registry <ref>]"; exit 2 ;;
esac
apptainer test $SIF 2>/dev/null || true
apptainer run --bind $PWD:/phd --pwd /phd $SIF check config/smoke.yaml
echo "image: $SIF  (executor.slurm.image in the config)"
