#!/bin/sh
# Call one agent tool: ./t.sh turn '{"degrees": 20}'
cd "$(dirname "$0")"; .venv-rua/bin/python penny_agent.py call "$@" | python3 -c '
import json,sys; r=json.load(sys.stdin); l=r.pop("look",r); print({k:v for k,v in r.items() if k not in("goal","cones","board")}, "| goal",l.get("goal"),"hit",l.get("cones_hit")); [print("   cone",c["distance_cm"],"cm",c["bearing_deg"],"deg","BLOCKS" if c["blocks_straight_path"] else "") for c in l.get("cones",[])]'
