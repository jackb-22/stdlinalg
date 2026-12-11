#!/usr/bin/env bash
# Checks the manual against the code: see generate.py.
exec python3 "$(dirname "$0")/generate.py" --check
