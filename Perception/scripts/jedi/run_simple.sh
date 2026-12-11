#!/bin/bash
# run a command inside the simulator container on Jedi (udocker, no admin rights); usage: run_simple.sh "<command>" ; cwd = /workspace/Perception
D=/data/franka/sebasmp; export UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp
exec nice -n 10 $D/venv/bin/udocker --quiet run --nobanner --volume=$D/Physics-Grounded_WMs:/workspace --workdir=/workspace/Perception \
  --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_DIR=/opt/conda --env=CONDA_PREFIX=/opt/conda/envs/simple --env=CMAKE_PREFIX_PATH=/opt/conda/envs/simple \
  --env=LD_LIBRARY_PATH=/opt/conda/envs/simple/lib --env=LANG=C.UTF-8 --env=LC_ALL=C.UTF-8 \
  --env=PATH=/opt/conda/envs/simple/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin simple bash -c "$1"
