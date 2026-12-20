#!/bin/bash
# After chain2 (the ONNX probe rerun and the 100 new models): the bigger text models again, the export now quantizing
# big matrices a chunk of rows at a time and running in a process of its own
S=scratch
while pgrep -f "scratchpad/chain2.sh" >/dev/null; do sleep 30; done
echo "chain2 done at $(date +%H:%M); bigger text models, round 2"
$S/bigtest/run.sh $S/bigtest/models.txt
echo "all done at $(date +%H:%M)"
