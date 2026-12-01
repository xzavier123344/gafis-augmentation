#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/datasets"
exec bash download.sh "$@"
