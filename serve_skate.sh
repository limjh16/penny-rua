#!/bin/sh
# RUA server + physics + the two skating tools, in one go. Usage: ./serve_skate.sh park   (stop: touch /tmp/penny-srv/stop)
cd "$(dirname "$0")" || exit 1
# Check before launching a server or opening a client connection.
if ! ../rua/.venv/bin/python -c 'from pennysim.flow import FLOW; raise SystemExit(FLOW.river is not None)'; then
  echo "Photo rig uses the offline trial lab. Run ./dev ./penny-rua/lab from the project root." >&2
  exit 1
fi
export BOARD=flow STRETCH=.75 UNTIL=0.08 DIR=${DIR:-/tmp/penny-srv} OMP_NUM_THREADS=1; mkdir -p $DIR; rm -f $DIR/board.json $DIR/tools.sock
./run_server.sh $1 & for i in $(seq 60); do [ -f $DIR/board.json ] && break; sleep .3; done; sleep 2
.venv-rua/bin/python skate_agent.py serve $1 > $DIR/agent.log 2>&1; wait
