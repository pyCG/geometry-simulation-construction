#!/usr/bin/zsh
# Build the Apptainer image of the pipeline ON THE CLUSTER (macOS cannot build Apptainer images; Apple Silicon also gives arm64,
# CLAIX is x86_64). Run from PhD/ on the cluster after the tree is synced (transfer.sh of a batch, step 1):
#
#   cd $HPCWORK/Parametrization/PhD && zsh 14_Production/apptainer/build.sh [def|archive <file.tar>|registry <image ref>]
#
#   def       (default) from 14_Production/apptainer/wbpipe.def: the same environment as the Dockerfile, built unprivileged
#             (Apptainer >= 1.1, user namespaces / --fakeroot; if the login node refuses, run this inside a short batch job)
#   archive   from a Docker archive: on a machine with Docker, from PhD/:
#               docker buildx build --platform linux/amd64 -f 14_Production/Dockerfile -t wbpipe:0.1.0 --load .
#               docker save wbpipe:0.1.0 -o wbpipe_0.1.0.tar
#               rsync -az wbpipe_0.1.0.tar claix-copy:'$HPCWORK/wbpipe/'
#   registry  from a registry the CI pushed to, e.g. docker://ghcr.io/<owner>/wbpipe:0.1.0 (apptainer remote login first if private)
#
# Images on $HPCWORK, never in $HOME (250 GB, backed up); the build cache and temp files too.
set -e
VERSION=0.1.0
OUT=${WBPIPE_IMAGE_DIR:-$HPCWORK/wbpipe}
SIF=$OUT/wbpipe_$VERSION.sif
mkdir -p $OUT $HPCWORK/apptainer/cache $HPCWORK/apptainer/tmp
export APPTAINER_CACHEDIR=$HPCWORK/apptainer/cache APPTAINER_TMPDIR=$HPCWORK/apptainer/tmp
[[ -f 14_Production/apptainer/wbpipe.def ]] || { echo "run from PhD/ (the folder with 14_Production)"; exit 2 }
case ${1:-def} in
  def)      apptainer build --fakeroot $SIF 14_Production/apptainer/wbpipe.def || apptainer build $SIF 14_Production/apptainer/wbpipe.def ;;
  archive)  apptainer build $SIF docker-archive://${2:?the .tar of docker save} ;;
  registry) apptainer build $SIF docker://${2:?e.g. ghcr.io/<owner>/wbpipe:$VERSION} ;;
  *)        echo "usage: build.sh [def|archive <tar>|registry <ref>]"; exit 2 ;;
esac
apptainer test $SIF 2>/dev/null || true
apptainer run --bind $PWD:/phd --pwd /phd/14_Production $SIF check config/smoke.yaml
echo "image: $SIF  (executor.slurm.image in the config)"
