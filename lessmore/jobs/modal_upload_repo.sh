#!/usr/bin/env bash
# Upload the committed repo state into the training volume for the Modal job.
set -euo pipefail
cd "$(dirname "$0")/../.."
SNAP=$(mktemp --suffix=.tar.gz)
trap 'rm -f "$SNAP"' EXIT
git archive HEAD | gzip > "$SNAP"
modal volume create more-deliberate-training 2>/dev/null || true
modal volume put more-deliberate-training "$SNAP" repo-snapshot.tar.gz
echo "repo snapshot uploaded"
