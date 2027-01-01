#!/bin/bash
export MODELRT_ROOT=scratch/vision/conv MODELRT_CACHE_DIR=${MC:-scratch/vision/mcache}
exec scratch/vision/cli/bin/vektor "$@"
