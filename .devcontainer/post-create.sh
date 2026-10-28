#!/bin/bash
set -e

export PATH="$HOME/.local/bin:$PATH"

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup venv and install packages
cd "${containerWorkspaceFolder:-$(pwd)}"
uv venv .venv
uv pip install --python .venv/bin/python huggingface_hub

# Install opencode CLI
curl -fsSL https://opencode.ai/install | bash -s

# Install agy (Antigravity CLI)
curl -fsSL https://antigravity.google/cli/install.sh | bash
