#!/bin/bash
# The imports the disk guard stopped (my profiling downloads had filled the disk), again one at a time
S=scratch
$S/rerun3/run.sh $S/rerun3/models.tsv
$S/rerun4/run.sh $S/rerun4/models.tsv
echo "all done at $(date +%H:%M)"
