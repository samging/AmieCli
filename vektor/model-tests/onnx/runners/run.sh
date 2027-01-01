#!/bin/bash
# Each ONNX model: a fresh scratch AMP, import, initModel (its check) and an answer of its kind, then everything deleted.
# Guarded: the process tree is killed at 6 GB of RAM or under 3 GB of free disk; its peak RAM is recorded
D=${D:-scratch/rerun4}
VEKTOR=${VEKTOR:-scratch/cli3/bin/vektor}
LIMIT_KB=$((6*1024*1024)); MINDISK_KB=$((3*1024*1024)); MAX_MB=2662
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
rss() { local t=$(tree $1 | paste -sd, -); [ -n "$t" ] && ps -o rss= -p $t 2>/dev/null | awk '{s+=$1} END {print s+0}' || echo 0; }
guarded() { # guarded <out> <seconds> cmd...: runs cmd, sets PEAK and WHY
  local outf=$1 secs=$2; shift 2; "$@" > "$outf" 2>&1 & local pid=$! start=$SECONDS; WHY=""
  while kill -0 $pid 2>/dev/null; do
    local r=$(rss $pid); [ "$r" -gt "$PEAK" ] && PEAK=$r
    local free=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
    [ "$r" -ge $LIMIT_KB ] && WHY="stopped: its RAM reached 6 GB"
    [ "$free" -lt $MINDISK_KB ] && WHY="stopped: free disk fell under 3 GB"
    [ $((SECONDS - start)) -gt $secs ] && WHY="stopped: no end after $secs s"
    if [ -n "$WHY" ]; then for p in $(tree $pid | tail -r); do kill -9 $p 2>/dev/null; done; break; fi
    sleep 1
  done; wait $pid 2>/dev/null
}
while IFS=$'\t' read -r group task repo mtype; do
  [ -z "$repo" ] && continue
  grep -q "^$repo	" $D/results.tsv 2>/dev/null && continue   # done in an earlier run
  name=$(basename "$repo" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9._\n-' '-')
  amp=$D/amp; rm -rf "$amp"; mkdir -p "$amp"; PEAK=0; t0=$SECONDS
  info=$(timeout 120 $VEKTOR --amp "$amp" hf info "$repo" 2>&1)
  mb=$(echo "$info" | grep -E "<- (what import takes|with it)" | grep -oE "\(([0-9.]+) (MB|GB|KB)[,)]" | awk '{v=substr($1,2); u=$2; if(u~/GB/)v*=1024; if(u~/KB/)v/=1024; s+=v} END {printf "%d", (s>0 && s<1) ? 1 : s}')
  if [ -z "$mb" ] || [ "$mb" = "0" ]; then
    line="FAIL	import	0	nothing import takes: $(echo "$info" | tail -2 | tr '\n' ' ' | cut -c1-200)"
  elif [ "$mb" -gt $MAX_MB ]; then
    line="SKIP	size	0	not run: the import takes $mb MB, over 2 GB (RAM)"
  else
    guarded $D/import.txt 3600 $VEKTOR --amp "$amp" hf import "$repo" --model-name "$name"
    if [ -n "$WHY" ]; then line="FAIL	import	$((SECONDS-t0))	$WHY"
    elif ! grep -qiE "imported|AMP/models" $D/import.txt || grep -qiE "^error|failed" $D/import.txt; then
      line="FAIL	import	$((SECONDS-t0))	$(grep -v '^\s*$' $D/import.txt | tail -2 | tr '\n' ' ' | cut -c1-250)"
    else
      guarded $D/out.txt 600 $VEKTOR --amp "$amp" $D/test.kts "$name" "$group" "$task" "$amp"
      steps=$(grep -o "passed its check in [0-9]* ms ([^)]*)" $D/out.txt | head -1 | cut -c1-200)
      r=$(grep "^RESULT" $D/out.txt | tail -1)
      if [ -n "$WHY" ]; then line="FAIL	answer	$((SECONDS-t0))	$WHY"
      elif [ -z "$r" ]; then line="FAIL	answer	$((SECONDS-t0))	the run printed no result: $(grep -v '^\s*$' $D/out.txt | tail -1 | cut -c1-200)"
      else line="$(echo "$r" | cut -f2,3)	$((SECONDS-t0))	$(echo "$r" | cut -f5-) ${steps:+| $steps}"; fi
    fi
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$repo" "$group" "$task" "$mtype" "${mb:-0}" "$(awk -v k=$PEAK 'BEGIN{printf "%.1f", k/1048576}')" "$line" >> $D/results.tsv
  rm -rf "$amp"
  echo "$(date +%H:%M) $(wc -l < $D/results.tsv | tr -d ' ')/100 $repo: $(echo "$line" | cut -f1,2) | free $(df -h /System/Volumes/Data | tail -1 | awk '{print $4}')"
done < "$1"
