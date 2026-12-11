#!/bin/bash
# all three depth versions of the before_after page rows, one card, one tree after the other
cd /data/franka/sebasmp/main
for t in current old recorded; do
  ./run_fp.sh 1 $(cd Perception && ls -d results/tests/flight_pose_diagnosis/scratch/jedi_in/$t/hand*) > jedi_in_$t.log 2>&1
  echo "$t rc=$? $(date +%T)" >> jedi_in_progress.log
done
echo "ALL DONE $(date +%T)" >> jedi_in_progress.log
