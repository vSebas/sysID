#!/bin/bash
# pilot: 3D form on every row, 38 throws, split over both cards
cd /data/franka/sebasmp/main
J=results/tests/flight_pose_diagnosis/scratch/jedi_in/all3d
clips=($(cd Perception && ls -d $J/hand*)); n=${#clips[@]}; h=$((n/2))
rm -f all3d_progress.log
(./run_fp.sh 0 "${clips[@]:0:h}" > all3d_0.log 2>&1; echo "card0 rc=$? $(date +%T)" >> all3d_progress.log) &
(./run_fp.sh 1 "${clips[@]:h}" > all3d_1.log 2>&1; echo "card1 rc=$? $(date +%T)" >> all3d_progress.log) &
wait; echo "ALL DONE $(date +%T)" >> all3d_progress.log
