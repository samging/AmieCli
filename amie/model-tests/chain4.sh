#!/bin/bash
# Last: the decoders whose KV cache the probe of cli2 sized as an image, again with cli3 (an empty cache)
S=scratch
while pgrep -f "scratchpad/chain3.sh" >/dev/null; do sleep 30; done
cat $S/rerun/results.tsv $S/rerun2/results.tsv $S/onnx200/results.tsv 2>/dev/null \
  | awk -F'\t' '$7=="FAIL" && $8=="check" && $10 ~ /past_key_values|position_ids/ {print $1}' | sort -u > $S/rerun3/list.txt
cat $S/onnx100/models.tsv $S/onnx200/models.tsv | grep -F -f $S/rerun3/list.txt | sort -u > $S/rerun3/models.tsv
echo "decoder rerun: $(wc -l < $S/rerun3/models.tsv | tr -d ' ') models, $(date +%H:%M)"
[ -s $S/rerun3/models.tsv ] && $S/rerun3/run.sh $S/rerun3/models.tsv
echo "all done at $(date +%H:%M)"
