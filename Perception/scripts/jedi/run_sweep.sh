#!/bin/bash
# gap sweep for the left camera: five trees per card, both cards
cd /data/franka/sebasmp/main
J=results/tests/flight_pose_diagnosis/scratch/jedi_in
one() { gpu=$1; shift; for t in "$@"; do FP_CONFIG=$J/sweep_config_left_only.yaml ./run_fp.sh $gpu $(cd Perception && ls -d $J/$t/hand*) > sweep_$t.log 2>&1; echo "$t rc=$? $(date +%T)" >> sweep_progress.log; done; }
rm -f sweep_progress.log
one 0 sweep_00ms sweep_04ms sweep_09ms sweep_14ms sweep_18ms &
one 1 sweep_00ms_c0 sweep_04ms_c0 sweep_09ms_c0 sweep_14ms_c0 sweep_18ms_c0 &
wait; echo "ALL DONE $(date +%T)" >> sweep_progress.log
