#!/bin/bash
# The simulator comparison on Jedi, from anywhere: [ISAAC=1] run_jedi.sh --all | --pilot | --validate | --isaac-sensitivity | --figures [--out DIR] [--friction DIR] [--fits-only]
# mujoco_fit.py runs in sim_env on the host (MuJoCo 3.16.0; numpy and scipy as in the SIMPLE container) and starts SIMPLE as a worker in the
# udocker container (SIM_WORKER_SIMPLE), with main/ mounted at /workspace. One process per simulator, one thread each, low priority.
# ISAAC=1: Isaac Sim as a third simulator, a worker in isaac_env (SIM_WORKER_ISAAC) started through isaac_run.sh, which sets the licence
# acceptance, the cache folder and the graphics card; what Isaac Sim prints goes to ISAAC_LOG (default: tmp/isaac_worker.log).
# OPENBLAS_CORETYPE=Haswell in all: numpy's OpenBLAS picks its kernels by the CPU (SkylakeX on Jedi; Pacman's CPU has no AVX-512) and their
# last digits differ, which is enough to move the scalar search on the rough cost. With the Haswell kernels the stored Pacman numbers of
# 2026-12-04 come out to the last digit. KERNELS=native run_jedi.sh ... leaves the choice to the CPU; SIM_PYTHON=... another Python for the script.
D=/data/franka/sebasmp; E=/opt/conda/envs/simple
cd $D/sysID/Perception || exit 1
export UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp MPLCONFIGDIR=$D/tmp/mpl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ "$KERNELS" = native ] || export OPENBLAS_CORETYPE=Haswell
export SIM_WORKER_SIMPLE="$D/venv/bin/udocker --quiet run --nobanner --volume=$D/sysID:/workspace --workdir=/workspace/Perception --env=HOME=/tmp \
--env=CONDA_DIR=/opt/conda --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=LC_ALL=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1 \
--env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 ${OPENBLAS_CORETYPE:+--env=OPENBLAS_CORETYPE=$OPENBLAS_CORETYPE} \
--env=PATH=$E/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin simple python scripts/sim_comparison/mujoco_fit.py --serve simple"
# PULSE_SERVER points nowhere: the audio start-up of Isaac Sim then finds no sound server and neither uses nor wakes the PulseAudio daemon of
# the account (a precaution on the shared machine; whether it would start one was not tested. Every login of the account starts one by itself).
# ISAAC_VARIANT=<a row of PHYSX in mujoco_fit.py>: Isaac Sim with those PhysX settings in place of the baseline.
# ISAAC_CPUS=<list as for taskset -c>: Isaac Sim on these processors only, with as many task and TBB threads (ISAAC_THREADS). Without it Isaac Sim
# starts 32 of each; they wait busily between the steps and keep 16 to 25 of the 48 processors occupied for one box.
[ -n "$ISAAC_CPUS" ] && export ISAAC_THREADS=$(env -u OMP_NUM_THREADS taskset -c $ISAAC_CPUS nproc)
[ -n "$ISAAC" ] && export SIM_WORKER_ISAAC="PULSE_SERVER=unix:/nonexistent ${ISAAC_CPUS:+taskset -c $ISAAC_CPUS }$D/isaac_run.sh scripts/sim_comparison/mujoco_fit.py --serve isaac 2>> ${ISAAC_LOG:-$D/tmp/isaac_worker.log}"
exec nice -n 10 ${SIM_PYTHON:-$D/sim_env/bin/python} scripts/sim_comparison/mujoco_fit.py "$@"
