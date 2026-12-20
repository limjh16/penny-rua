#!/bin/sh
set -eu
export UV_PYTHON_DOWNLOADS=never
export UV_PYTHON_PREFERENCE=only-system
exec /home/bb/.local/bin/uv run --project /home/bb/penny-motion --frozen --no-sync --python /usr/bin/python3 python /home/bb/jetson-nav/forward_pipeline.py "$@"
