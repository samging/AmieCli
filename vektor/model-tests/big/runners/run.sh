#!/bin/bash
# Bigger text models through initModelOptimized (streamed export), one at a time, each deleted after its test.
# Guarded by real memory (macOS footprint, which leaves out mapped file pages the system can drop) at 6 GB and free
# disk at 3 GB; peak footprint and peak resident size recorded. Every failure is logged with its reason in fail.log
D=scratch/bigtest
PY=~/GitHubRepository/AmieConversion/llm2pte/.venv/bin/python
VEKTOR=~/GitHubRepository/AmieCli/vektor/build/install/vektor/bin/vektor
LIMIT_KB=$((6*1024*1024)); MINDISK_KB=$((3*1024*1024))
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
rss() { local t=$(tree $1 | paste -sd, -); ps -o rss= -p $t 2>/dev/null | awk '{s+=$1} END {print s+0}'; }
foot() { local args=""; for p in $(tree $1); do args="$args -p $p"; done
  footprint $args 2>/dev/null | awk '/Footprint:/ {v=$(NF-1); u=$NF; if(u=="MB")v*=1024; if(u=="GB")v*=1048576; if(u=="B")v/=1024; s+=v} END {printf "%d", s}'; }
while read -r repo; do
  [ -z "$repo" ] && continue
  grep -q "^$repo	" $D/results.tsv 2>/dev/null && continue
  name=$(basename "$repo" | tr 'A-Z' 'a-z')
  amp=$D/amp; rm -rf "$amp"; mkdir -p "$amp/models/text"; peak=0; peakrss=0; why=""; t0=$SECONDS
  prep=$($PY -I $D/prepare.py "$repo" "$amp/models/text/$name" 2>&1 | tail -1)
  params=$(echo "$prep" | awk '{print $2}')
  if [[ "$prep" == OK* ]]; then
    $VEKTOR --amp "$amp" $D/test2.kts "$name" "$repo" > $D/out.txt 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      f=$(foot $pid); r=$(rss $pid); [ "${f:-0}" -gt "$peak" ] && peak=$f; [ "$r" -gt "$peakrss" ] && peakrss=$r
      free=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
      [ "${f:-0}" -ge $LIMIT_KB ] && why="stopped: its memory reached 6 GB"
      [ "$free" -lt $MINDISK_KB ] && why="stopped: free disk fell under 3 GB"
      [ $((SECONDS - t0)) -gt 5400 ] && why="stopped: no end after 90 minutes"
      if [ -n "$why" ]; then for p in $(tree $pid | tail -r); do kill -9 $p 2>/dev/null; done; break; fi
      sleep 2
    done
    wait $pid 2>/dev/null
    line=$(grep "^RESULT" $D/out.txt | tail -1)
    [ -n "$why" ] && line="RESULT	FAIL				$why"
    [ -z "$line" ] && line="RESULT	FAIL				the run printed no result"
    warn=$(grep "^SAID" $D/out.txt | head -1 | cut -f2 | cut -c1-300)
  else line="RESULT	FAIL				prepare: $(echo "$prep" | cut -c1-250)"; warn=""; fi
  gb() { awk -v k=$1 'BEGIN{printf "%.1f", k/1048576}'; }
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$repo" "${params:-0}" "$(gb $peak)" "$(gb $peakrss)" "${line#RESULT	}" "$warn" >> $D/results.tsv
  if [[ "$line" == *FAIL* ]]; then
    { echo "=== $(date '+%Y-%m-%d %H:%M') $repo (${params:-?} parameters): peak memory $(gb $peak) GB, resident $(gb $peakrss) GB, $((SECONDS - t0)) s"
      echo "why: $(echo "$line" | cut -f6-)"
      echo "the run's last lines:"; grep -v "^\s*$" $D/out.txt 2>/dev/null | grep -iv "warning" | tail -25 | cut -c1-400; echo; } >> $D/fail.log
  fi
  $PY -I $D/cleanup.py "$repo"; rm -rf "$amp"
  echo "$(date +%H:%M) $repo: $(echo "$line" | cut -f2) | memory $(gb $peak) GB | free $(df -h /System/Volumes/Data | tail -1 | awk '{print $4}')"
done < "$1"
