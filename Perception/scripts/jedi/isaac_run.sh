#!/bin/bash
# Isaac Sim with every cache under the sebasmp folder; licence accepted by the user on 6 Dec 2026
export HOME=/data/franka/sebasmp/isaac_home TMPDIR=/data/franka/sebasmp/tmp OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
exec /data/franka/sebasmp/isaac_env/bin/python "$@"
