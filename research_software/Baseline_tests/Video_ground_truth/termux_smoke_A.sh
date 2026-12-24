#!/data/data/com.termux/files/usr/bin/bash
set -e
mkdir -p "$HOME/ppe_quality_replay_A"
python -m zipfile -e "$HOME/storage/downloads/termux_remote_quality_A_v1.zip" "$HOME/ppe_quality_replay_A"
cd "$HOME/ppe_quality_replay_A"
python termux_remote_quality.py run --max-frames 2
wc -l remote_yolo26n960.jsonl
