#!/bin/sh
set -eu
mkdir -p /workspace/submission
for name in candidate.json miles.patch sglang.patch NOTES.md; do cp /opt/search-r1-starter/"$name" /workspace/submission/"$name"; done
