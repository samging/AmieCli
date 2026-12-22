#!/bin/bash
# After chain.sh (the ONNX false-failure rerun, then the big text models): the first 100's check failures again with
# the fixed probes, then 100 new ONNX models. Each on its own CLI copy (cli2), one model at a time, each deleted after.
S=scratch
while pgrep -f "scratchpad/chain.sh" >/dev/null; do sleep 30; done
echo "chain.sh done at $(date +%H:%M)"
# bge-m3 again when it failed in the first rerun (its CLI's jars were replaced while it ran)
grep -q "^BAAI/bge-m3	.*	OK	" $S/rerun/results.tsv || grep -P "\tBAAI/bge-m3\t" $S/onnx100/models.tsv >> $S/rerun2/models.tsv
$S/rerun2/run.sh $S/rerun2/models.tsv
echo "probe rerun done at $(date +%H:%M); 100 new models"
$S/onnx200/run.sh $S/onnx200/models.tsv
echo "all done at $(date +%H:%M)"
