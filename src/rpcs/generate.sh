#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
exec "${PYTHON:-python3}" -m src.rpcs.generate_proto
