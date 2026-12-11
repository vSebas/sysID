#!/bin/bash
# friction check: poses for fric_same, fric_current, fric_oneform; 2 processes per card
D=/data/franka/sebasmp; P=$D/main/Perception; cd $P || exit 1
J=results/tests/flight_pose_diagnosis/scratch/jedi_in
export PERCEPTION_CONFIG=configs/pipeline.yaml TMPDIR=$D/tmp
BOX=assets/libero_butter_s0.01/libero_butter_visual.obj; CAN=assets/libero_tomato_sauce_s0.01/textured.obj
rm -f $D/main/fric_progress.log
ls -d $J/fric_same/hand* $J/fric_current/hand* $J/fric_oneform/hand* > $D/main/fric_all.txt
for k in 0 1 2 3; do
 ( for obj in box can; do
     if [ $obj = can ]; then mesh=$CAN; clips=$(awk "NR%4==$k" $D/main/fric_all.txt | grep c232r18); else mesh=$BOX; clips=$(awk "NR%4==$k" $D/main/fric_all.txt | grep -v c232r18); fi
     [ -z "$clips" ] && continue
     CUDA_VISIBLE_DEVICES=$((k%2)) nice -n 10 $D/fp_env/bin/python -u scripts/poses_jedi.py run --mesh $mesh --threads 4 --seed 0 $clips > $D/main/fric_${k}_$obj.log 2>&1
     echo "worker$k $obj rc=$? $(date +%T)" >> $D/main/fric_progress.log
   done ) &
done
wait; echo "ALL DONE $(date +%T)" >> $D/main/fric_progress.log
