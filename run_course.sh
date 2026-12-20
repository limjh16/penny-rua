#!/bin/sh
# Server + simulator + course, start to finish. Usage: PORT=8792 DIR=/tmp/penny-srv ./run_course.sh slalom
cd "$(dirname "$0")"; export PORT=${PORT:-8792} DIR=${DIR:-/tmp/penny-srv}; mkdir -p $DIR results; rm -f $DIR/board.json
timeout 400 ./run_server.sh $1 >/dev/null 2>&1 &
for i in $(seq 60); do [ -f $DIR/board.json ] && break; sleep .3; done; sleep 2
timeout 360 .venv-rua/bin/python rua_course.py $1 > results/rua_$1.log 2>&1; touch $DIR/stop; sleep 4
cp $DIR/trace.npz results/rua_$1.npz; tail -1 results/rua_$1.log
