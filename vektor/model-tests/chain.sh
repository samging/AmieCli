#!/bin/bash
# The ONNX run, then its false failures again with the fixed CLI, then the bigger text models
S=scratch; D=$S/onnx100; R=$S/rerun; B=$S/bigtest
while pgrep -f "onnx100/run.sh" >/dev/null; do sleep 30; done
echo "ONNX run done at $(date +%H:%M)"
# Failed only because the old hf info printed a model with external data as 0 MB
awk -F'\t' '$7=="FAIL" && $8=="import" && $10 ~ /^nothing import takes/ {print $1}' $D/results.tsv > $R/misfailed.txt
grep -F -f $R/misfailed.txt $D/models.tsv > $R/models2.tsv
echo "rerunning $(wc -l < $R/models2.tsv | tr -d ' ') with the fixed CLI"
$R/rerun.sh $R/models2.tsv
echo "rerun done at $(date +%H:%M); bigger text models"
$B/run.sh $B/models.txt
echo "all done at $(date +%H:%M)"
