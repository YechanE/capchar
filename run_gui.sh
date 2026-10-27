#!/usr/bin/env bash
# 가짜 장치로 CapChar GUI 실행 (Ubuntu). 실제 장비는: ./run_gui.sh --hardware
cd "$(dirname "$0")" || exit 1
.venv/bin/python main.py "$@"
status=$?
if [ "$status" -ne 0 ] && [ -t 0 ]; then
    read -r -p "Exited with code $status. Press Enter to close." _
fi
exit "$status"
