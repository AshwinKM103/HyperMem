#!/bin/bash
# HyperMem Baseline Training
# Trains a baseline model with default configuration
# Usage:
#   bash scripts/train_baseline.sh              # Run full baseline training
#   bash scripts/train_baseline.sh --dry-run    # Show what would run

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DRY_RUN=${DRY_RUN:-0}

# Parse arguments
for arg in "$@"; do
    case $arg in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: bash scripts/train_baseline.sh [--dry-run]"
            exit 1
            ;;
    esac
done

# ===== Load environment =====
if [ -f "$PROJECT_ROOT/.env.local" ]; then
    source "$PROJECT_ROOT/.env.local"
fi

if [ -f "$PROJECT_ROOT/.env" ]; then
    source "$PROJECT_ROOT/.env"
fi

# Set defaults if not loaded from .env files
CONDA_ENV="${CONDA_ENV:-hypermem}"
HYPERMEM_EXPERIMENT_NAME="${HYPERMEM_EXPERIMENT_NAME:-baseline}"
HYPERMEM_USE_RERANKER="${HYPERMEM_USE_RERANKER:-false}"
HYPERMEM_INITIAL_CANDIDATES="${HYPERMEM_INITIAL_CANDIDATES:-100}"
HYPERMEM_TOPIC_TOP_K="${HYPERMEM_TOPIC_TOP_K:-15}"
HYPERMEM_EPISODE_TOP_K="${HYPERMEM_EPISODE_TOP_K:-25}"
HYPERMEM_FACT_TOP_K="${HYPERMEM_FACT_TOP_K:-30}"

# ===== Prepare environment =====
echo "========================================"
echo "  HyperMem Baseline Training"
echo "========================================"
echo "  Experiment:  $HYPERMEM_EXPERIMENT_NAME"
echo "  Reranker:    $HYPERMEM_USE_RERANKER"
echo "  Config:      C=$HYPERMEM_INITIAL_CANDIDATES T=$HYPERMEM_TOPIC_TOP_K E=$HYPERMEM_EPISODE_TOP_K F=$HYPERMEM_FACT_TOP_K"
echo "  Dry run:     $([ "$DRY_RUN" = "1" ] && echo "YES" || echo "NO")"
echo "========================================"
echo ""

# Export variables for subprocess
export HYPERMEM_EXPERIMENT_NAME
export HYPERMEM_USE_RERANKER
export HYPERMEM_INITIAL_CANDIDATES
export HYPERMEM_TOPIC_TOP_K
export HYPERMEM_EPISODE_TOP_K
export HYPERMEM_FACT_TOP_K

# ===== Activate conda =====
if [ "$DRY_RUN" != "1" ]; then
    if ! command -v conda &> /dev/null; then
        echo "ERROR: conda not found"
        echo "Install conda from: https://docs.conda.io/projects/conda/en/latest/user-guide/install/"
        exit 1
    fi

    eval "$(conda shell.bash hook)"

    if ! conda info --envs | grep -q "^$CONDA_ENV "; then
        echo "ERROR: Conda environment '$CONDA_ENV' not found"
        echo "Create it with: conda create -n $CONDA_ENV python=3.12 -y && conda activate $CONDA_ENV && pip install -r requirements.txt"
        exit 1
    fi

    conda activate "$CONDA_ENV"
    echo "✓ Conda environment activated: $CONDA_ENV"
fi

# ===== Build the command =====
cd "$PROJECT_ROOT"

# Baseline runs stages 1-5 (extraction through response generation, excluding final evaluation)
CMD="python hypermem/main/eval.py --start 1 --end 5"

echo "[RUN] $CMD"
echo ""

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY RUN: Command would execute the above"
    exit 0
fi

# ===== Run evaluation =====
if ! eval "$CMD"; then
    echo ""
    echo "❌ Baseline training failed"
    exit 1
fi

echo ""
echo "========================================"
echo "✓ Baseline training complete!"
echo "========================================"
echo ""
echo "Results saved to: $PROJECT_ROOT/results/$HYPERMEM_EXPERIMENT_NAME/"
echo "Next: bash scripts/eval_latest.sh"
echo "========================================"
