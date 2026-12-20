#!/bin/bash
# FoundationPose environment for Jedi's RTX 5090 cards, everything inside $SIA_BASE, your own folder on the machine (no admin rights, no docker).
# Needs external/FoundationPose (the patched code) and checkpoints/foundationpose (the weights) in this clone, copied from Pacman.
set -x
D=${SIA_BASE:?Set SIA_BASE to your own folder on this machine first, for example: export SIA_BASE=/data/franka/<your folder> (put the line in ~/.bashrc)}; E=$D/fp_env; FP=$(cd "$(dirname "$0")/../.." && pwd)/external/FoundationPose
export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python TMPDIR=$D/tmp PATH=$HOME/.local/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.4; export PATH=$CUDA_HOME/bin:$PATH; export TORCH_CUDA_ARCH_LIST="9.0+PTX"   # the host nvcc (12.4) does not know the 5090 (sm_120); PTX is compiled for it at load time
mkdir -p $D/tmp
[ -d $E ] || uv venv --python 3.11 $E || exit 1
PIP="uv pip install --python $E/bin/python"
$PIP torch torchvision --index-url https://download.pytorch.org/whl/cu128 || exit 2
$PIP "numpy>=2" scipy scikit-learn h5py joblib "PyYAML>=6" "ruamel.yaml>=0.18" opencv-python-headless imageio open3d trimesh transformations matplotlib pandas Pillow "kornia>=0.7" "omegaconf>=2.3" psutil tqdm warp-lang scikit-image ninja pybind11 setuptools wheel cmake || exit 3
$E/bin/python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0),torch.cuda.get_arch_list())" || exit 4
# nvdiffrast (CUDA rasteriser; compiled with the host toolkit)
$PIP --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git || exit 5
# pytorch3d: only transforms and python-side classes are used by the pose path; CPU build of its extension
FORCE_CUDA=0 nice -n 10 $PIP --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git || exit 6
# mycpp (pose clustering)
cd $FP/mycpp && rm -rf build && mkdir build && cd build && $E/bin/cmake .. -DPYTHON_EXECUTABLE=$E/bin/python -DPython_EXECUTABLE=$E/bin/python -Dpybind11_DIR=$($E/bin/python -m pybind11 --cmakedir) && make -j8 || exit 7
[ -e $FP/weights ] || ln -s ../../checkpoints/foundationpose $FP/weights
cd $FP && $E/bin/python -c "import Utils, estimater; print('imports ok', Utils.mycpp)" || exit 8
echo BUILD_OK
