#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
destination=${1:-reproduction}
device=${2:-cpu}
export TOKENIZERS_PARALLELISM=false

python -u train.py --device "$device" --method full --out "$destination/full.json"
python -u train.py --device "$device" --method lora --rank 64 --out "$destination/lora-r64.json"
python -u train.py --device "$device" --method qlora --rank 64 --out "$destination/qlora-r64.json"
python -u train.py --device "$device" --method lora --rank 16 --out "$destination/lora-r16.json"
python summarize.py "$destination"
