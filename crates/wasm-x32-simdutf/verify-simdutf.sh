#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/csrc"
sha256sum -c simdutf.sha256
