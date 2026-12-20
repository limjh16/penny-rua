#!/bin/sh
# Start the real RUA server plus the MuJoCo board. Usage: ./run_server.sh [course|none]
cd "$(dirname "$0")"; D=${DIR:-/tmp/penny-srv}; PORT=${PORT:-8792}; mkdir -p $D; rm -f $D/stop $D/board.json $D/trace.npz
rm -rf $D/cfg; cp -r rua/cfg $D/cfg
RUA=${RUA_CHECKOUT:-$HOME/rua}/target/release/hebbian-rua-server
"$RUA" serve --config rua/server.json --configuration-directory $D/cfg --profile-directory rua/robots \
  --work-directory $D --local-only-no-remote-cameras --http-address 127.0.0.1:$PORT --media-address 127.0.0.1:0 > $D/server.log 2>&1 &
S=$!; trap 'kill $S 2>/dev/null' EXIT INT TERM
OMP_NUM_THREADS=1 .venv-rua/bin/python -m pennysim.plant $D "${1:-none}" > $D/plant.log 2>&1
