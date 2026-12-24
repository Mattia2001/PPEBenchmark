#!/data/data/com.termux/files/usr/bin/bash
set -e
cd "$HOME/ppe_quality_replay_A"
python termux_remote_quality.py run
wc -l remote_yolo26n960.jsonl
cp remote_yolo26n960.jsonl "$HOME/storage/downloads/remote_yolo26n960_A_v1.jsonl"
echo 'REMOTE_A_REPLAY_COMPLETE'
