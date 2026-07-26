#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ $# -lt 1 ]]; then
  echo "用法: bash train.sh /path/to/bundle [额外 train.py 参数]"
  exit 2
fi

BUNDLE_DIR="$1"
shift

python validate_bundle.py "$BUNDLE_DIR"
python train.py "$BUNDLE_DIR" --output outputs "$@"
