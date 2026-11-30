#!/usr/bin/zsh
### One-time Python environment for 07_surrogates (mlsurr) on CLAIX. Run on a GPU login node, so the check at the end sees an H100:
###     ssh claix-gpu;  cd <repo>/3_optimization/07_surrogates/cluster;  zsh env_claix.sh
### Miniforge (Anaconda is blocked on CLAIX) -> environment "mlsurr": PyTorch with CUDA, PyTorch Geometric, torch_scatter,
### NVIDIA PhysicsNeMo, and what mlsurr and wbpipe.curve_gp import. Running it again only repeats the installs and the check.
set -e
ENV=mlsurr
if [ ! -d "$HOME/miniforge3" ]; then
    curl -L -o /tmp/miniforge_$USER.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge_$USER.sh -b -p "$HOME/miniforge3" && rm /tmp/miniforge_$USER.sh
fi
source "$HOME/miniforge3/bin/activate"
conda env list | grep -q "^$ENV " || conda create -y -n $ENV python=3.12
conda activate $ENV

pip install torch                                   # the Linux wheel carries its own CUDA runtime
pip install numpy scipy pandas scikit-learn matplotlib pytest
pip install torch_geometric
# torch_scatter: a ready wheel for this PyTorch and CUDA if PyG publishes one, otherwise built here against the CUDA module
TORCH=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA=$(python -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")
pip install torch_scatter -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html --only-binary torch_scatter || {
    module load CUDA
    FORCE_CUDA=1 pip install --no-build-isolation --no-binary torch_scatter torch_scatter
}
pip install nvidia-physicsnemo

cd "$(dirname "$0")/.."
python - <<'PY'
import torch, physicsnemo, torch_geometric, torch_scatter
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU seen:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(none on this node)")
print("physicsnemo", physicsnemo.__version__, "| torch_geometric", torch_geometric.__version__, "| torch_scatter", torch_scatter.__version__)
if torch.cuda.is_available():                       # the scatter of the message passing on the GPU
    out = torch_scatter.scatter(torch.ones(4, 2, device="cuda"), torch.tensor([0, 0, 1, 1], device="cuda"), dim=0, reduce="sum")
    assert out.is_cuda and out.sum().item() == 8.0
    print("torch_scatter runs on the GPU")
PY
python -m pytest tests/test_device.py tests/test_models.py -q -rs
