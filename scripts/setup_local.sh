#!/bin/bash
# HyperMem Local Development Setup
# One-time initialization for local development environment
# Usage: bash scripts/setup_local.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_LOCAL="$PROJECT_ROOT/.env.local"
ENV_DEV="$PROJECT_ROOT/.env.dev"

echo "========================================"
echo "  HyperMem Development Setup"
echo "========================================"
echo "  Project root: $PROJECT_ROOT"
echo "========================================"

# ===== Detect environment =====
if command -v conda &> /dev/null; then
    echo "[1/4] Conda detected ✓"
    CONDA_ENV="hypermem"

    # Check if conda environment exists
    if conda info --envs | grep -q "^$CONDA_ENV "; then
        echo "      Environment '$CONDA_ENV' exists ✓"
    else
        echo "      Environment '$CONDA_ENV' not found"
        echo "      To create it, run:"
        echo "      conda create -n $CONDA_ENV python=3.12 -y"
        echo "      conda activate $CONDA_ENV"
        echo "      pip install -r $PROJECT_ROOT/requirements.txt"
    fi
else
    echo "[1/4] Conda not found (install from conda.io if needed)"
fi

# ===== Create run directory =====
echo "[2/4] Creating run directory..."
RUNS_DIR="$PROJECT_ROOT/hypermem_runs"

# Check if /mnt/ssd is available and has space
if [ -d "/mnt/ssd" ] && [ -w "/mnt/ssd" ]; then
    # Create symlink to /mnt/ssd if it has available space
    if [ ! -e "$RUNS_DIR" ]; then
        mkdir -p /mnt/ssd/hypermem_runs
        ln -s /mnt/ssd/hypermem_runs "$RUNS_DIR"
        echo "      Created runs symlink: $RUNS_DIR -> /mnt/ssd/hypermem_runs ✓"
    else
        echo "      Runs directory exists: $RUNS_DIR ✓"
    fi
else
    # Fallback to local directory
    mkdir -p "$RUNS_DIR"
    echo "      Created runs directory: $RUNS_DIR ✓"
fi

# Ensure results directory exists
mkdir -p "$PROJECT_ROOT/results"
echo "      Results directory: $PROJECT_ROOT/results ✓"

# ===== Create .env.local template =====
echo "[3/4] Setting up environment configuration..."
if [ ! -f "$ENV_LOCAL" ]; then
    cat > "$ENV_LOCAL" << 'EOF'
# HyperMem Local Development Configuration
# This file is gitignored and local to your machine

# Conda environment
CONDA_ENV=hypermem

# Experiment configuration
HYPERMEM_EXPERIMENT_NAME=local-dev
HYPERMEM_USE_RERANKER=false
HYPERMEM_INITIAL_CANDIDATES=50
HYPERMEM_TOPIC_TOP_K=5
HYPERMEM_EPISODE_TOP_K=5
HYPERMEM_FACT_TOP_K=10

# Model endpoints (assumes local vLLM services)
# For embedding model: bash scripts/serve_embedding.sh
# For reranker model: bash scripts/serve_reranker.sh
EMBEDDING_BASE_URL=http://localhost:11810/v1
RERANKER_BASE_URL=http://localhost:12810

# LLM API key (OpenRouter or OpenAI)
# OPENROUTER_API_KEY=sk-...
# OPENAI_API_KEY=sk-...

# Logging level (DEBUG, INFO, WARNING, ERROR)
LOG_LEVEL=INFO

# DRY_RUN enables printing commands without executing (for debugging)
# DRY_RUN=1
EOF
    echo "      Created .env.local template ✓"
    echo "      Edit $ENV_LOCAL to customize configuration"
else
    echo "      .env.local already exists, skipping ✓"
fi

# Create .env.dev with common aliases (for reference)
if [ ! -f "$ENV_DEV" ]; then
    cat > "$ENV_DEV" << 'EOF'
# HyperMem Development Aliases
# Source this file to enable command shortcuts:
#   source .env.dev
#
# Then use shortcuts like:
#   train-baseline
#   eval-latest
#   view-metrics

alias train="python -m hypermem.main.eval --start 1 --end 2"
alias eval="python -m hypermem.main.eval --start 3"
alias eval-stages="python -m hypermem.main.eval"
alias view-metrics='bash scripts/view_metrics.sh'
EOF
    echo "      Created .env.dev reference ✓"
fi

# ===== Verify dependencies =====
echo "[4/4] Verifying Python dependencies..."
MISSING_DEPS=()

for pkg in numpy pydantic python-dotenv hydra-core omegaconf openai torch transformers sentence-transformers nltk rank-bm25; do
    if python -c "import $pkg" 2>/dev/null; then
        : # Package found
    else
        MISSING_DEPS+=("$pkg")
    fi
done

if [ ${#MISSING_DEPS[@]} -eq 0 ]; then
    echo "      All core dependencies found ✓"
else
    echo "      Missing dependencies: ${MISSING_DEPS[*]}"
    echo "      Install with: pip install -r $PROJECT_ROOT/requirements.txt"
fi

echo ""
echo "========================================"
echo "✓ Setup complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Activate conda: conda activate $CONDA_ENV"
echo "  2. Edit configuration: vim .env.local"
echo "  3. Run evaluation: bash scripts/eval_latest.sh"
echo "  4. View results: ls -la results/"
echo ""
echo "For model services (optional):"
echo "  # Terminal 1: embedding model"
echo "  bash scripts/serve_embedding.sh"
echo "  # Terminal 2: reranker model"
echo "  bash scripts/serve_reranker.sh"
echo ""
echo "Documentation: see README.md for detailed usage"
echo "========================================"
