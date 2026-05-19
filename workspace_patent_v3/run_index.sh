#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# macOS can mark editable-install .pth files as hidden after a forced shutdown.
# Hidden .pth files are ignored by Python, which causes "No module named graphrag".
chflags nohidden .venv/lib/python3.12/site-packages/_editable_impl_graphrag*.pth 2>/dev/null || true

export PYTHONPATH="$REPO_ROOT/packages/graphrag:$REPO_ROOT/packages/graphrag-cache:$REPO_ROOT/packages/graphrag-chunking:$REPO_ROOT/packages/graphrag-common:$REPO_ROOT/packages/graphrag-input:$REPO_ROOT/packages/graphrag-llm:$REPO_ROOT/packages/graphrag-storage:$REPO_ROOT/packages/graphrag-vectors${PYTHONPATH:+:$PYTHONPATH}"
export GRAPHRAG_EMBED_FLUSH_MULTIPLIER="${GRAPHRAG_EMBED_FLUSH_MULTIPLIER:-10}"

uv run graphrag index --root ./workspace_patent_v3 "$@"
