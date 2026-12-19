#!/bin/bash
# Host side of the pipeline on Jedi, everything inside /data/franka/sebasmp (no admin rights, no docker). Run once from anywhere:
#   bash Perception/scripts/jedi/build_pipe_env.sh
# 1. the Python environment of the host stages (overview, prepare with SAM2, lag, correct, analyse, friction plan, reports): pipe_env, the
#    packages of requirements.lock.txt with PyTorch built for the RTX 5090 cards (cu128), linked as Perception/.venv so that the commands of
#    the README are the same as on Pacman;
# 2. SAM2 (external/sam2 at the commit Pacman uses);
# 3. links to the recordings (Perception/data) and to what FoundationPose needs (its code and weights, set up by build_fp_env.sh under main/Perception).
# The SAM2 weights (checkpoints/sam2.1_hiera_tiny.pt, prepare.sam2_checkpoint) are copied from Pacman; they are not downloaded here.
set -x
D=/data/franka/sebasmp; E=$D/pipe_env; R=$(cd "$(dirname "$0")/../.." && pwd); OLD=$D/main/Perception
export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python TMPDIR=$D/tmp PATH=$HOME/.local/bin:$PATH
mkdir -p $D/tmp $R/external $R/checkpoints $R/results
[ -d $E ] || uv venv --python 3.12 $E || exit 1
PIP="uv pip install --python $E/bin/python"
$PIP torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 || exit 2
grep -v -E "^(torch|torchvision|triton|nvidia-|-e )" $R/requirements.lock.txt > $D/tmp/pipe_requirements.txt
$PIP -r $D/tmp/pipe_requirements.txt || exit 3
[ -d $R/external/sam2 ] || { git clone https://github.com/facebookresearch/sam2.git $R/external/sam2 && git -C $R/external/sam2 checkout -q 2b90b9f; } || exit 4
SAM2_BUILD_CUDA=0 $PIP --no-deps -e $R/external/sam2 || exit 5
[ -e $R/.venv ] || ln -s $E $R/.venv
[ -e $R/data ] || ln -s /data/franka/experiments $R/data   # the recordings where the recording software writes them (read-only)
[ -e $R/external/FoundationPose ] || ln -s $OLD/external/FoundationPose $R/external/FoundationPose
[ -e $R/checkpoints/foundationpose ] || ln -s $OLD/checkpoints/foundationpose $R/checkpoints/foundationpose
cd $R && .venv/bin/python -c "import torch, sam2, cv2, h5py, yaml, scipy, matplotlib; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('sam2', sam2.__file__)" || exit 6
echo BUILD_OK
