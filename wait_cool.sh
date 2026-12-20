#!/bin/bash
end=$((SECONDS+${2:-900}))
while [ $SECONDS -lt $end ]; do
  f=$(ls -t /home/bb/penny-motion/traces/main/.controller-*.partial 2>/dev/null | head -1)
  t=$(tail -c 6000 "$f" | grep -ao '"temperaturesCelsius":\[[^]]*\]' | tail -1 | sed 's/.*\[//; s/\]//' | cut -d, -f2)
  age=$(( $(date +%s) - $(stat -c %Y "$f") ))
  echo "$(date +%T) shoulder ${t}C (reading ${age}s old)"
  [ -n "$t" ] && [ $age -lt 15 ] && awk "BEGIN{exit !($t<=$1)}" && { echo COOL; exit 0; }
  sleep 15
done
echo "STILL HOT"; exit 1
