#!/bin/bash
# FoundationPose register on Jedi (no docker). Usage: run_fp.sh <gpu index> <clip folder> [<clip folder> ...]   (paths relative to Perception/)
# Uses one graphics card; needs a Jedi reservation.
D=/data/franka/sebasmp; P=$D/main/Perception; gpu=$1; shift
cd $P || exit 1
export CUDA_VISIBLE_DEVICES=$gpu PERCEPTION_CONFIG=${FP_CONFIG:-results/tests/flight_pose_diagnosis/pipeline_all_sets.yaml} TMPDIR=$D/tmp
exec nice -n 10 $D/fp_env/bin/python -u scripts/poses.py run --mesh assets/libero_butter_s0.01/libero_butter_visual.obj --threads 4 --seed 0 "$@"
