#!/bin/bash
# After chain4: bge-m3 (never re-queued: chain2's grep -P isn't in macOS grep) and a model under 1 MB the size sum rounded to 0
S=scratch
while pgrep -f "scratchpad/chain4.sh" >/dev/null; do sleep 30; done
echo "last rerun: $(wc -l < $S/rerun4/models.tsv | tr -d ' ') models, $(date +%H:%M)"
$S/rerun4/run.sh $S/rerun4/models.tsv
echo "all done at $(date +%H:%M)"
