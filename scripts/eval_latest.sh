#!/bin/bash
# HyperMem Latest Experiment Evaluation
# Evaluates the most recent experiment run (stage 6: LLM-as-judge evaluation)
# Usage:
#   bash scripts/eval_latest.sh              # Evaluate latest experiment
#   bash scripts/eval_latest.sh --dry-run    # Show what would run
#   bash scripts/eval_latest.sh --experiment exp-name  # Evaluate specific experiment

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="$PROJECT_ROOT/results"
DRY_RUN=${DRY_RUN:-0}
EXPERIMENT_NAME=""

# Parse arguments
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --experiment)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: bash scripts/eval_latest.sh [--dry-run] [--experiment <name>]"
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

# ===== Find experiment =====
if [ -z "$EXPERIMENT_NAME" ]; then
    # Find the most recently modified experiment directory
    if [ ! -d "$RESULTS_DIR" ] || [ -z "$(ls -A "$RESULTS_DIR")" ]; then
        echo "ERROR: No experiments found in $RESULTS_DIR"
        echo "Run a training script first: bash scripts/train_baseline.sh"
        exit 1
    fi

    EXPERIMENT_NAME=$(find "$RESULTS_DIR" -maxdepth 1 -type d -printf '%T@ %f\n' | sort -rn | head -1 | awk '{print $2}')
fi

# Verify experiment exists
EXPERIMENT_PATH="$RESULTS_DIR/$EXPERIMENT_NAME"
if [ ! -d "$EXPERIMENT_PATH" ]; then
    echo "ERROR: Experiment not found: $EXPERIMENT_NAME"
    echo "Available experiments:"
    ls -1 "$RESULTS_DIR" | sed 's/^/  /'
    exit 1
fi

# Verify stage 5 outputs exist (responses.json)
if [ ! -f "$EXPERIMENT_PATH/responses.json" ]; then
    echo "ERROR: Incomplete experiment - responses.json not found"
    echo "Path: $EXPERIMENT_PATH/responses.json"
    echo "Run training first: bash scripts/train_baseline.sh"
    exit 1
fi

# ===== Prepare environment =====
echo "========================================"
echo "  HyperMem Evaluation"
echo "========================================"
echo "  Experiment:  $EXPERIMENT_NAME"
echo "  Path:        $EXPERIMENT_PATH"
echo "  Dry run:     $([ "$DRY_RUN" = "1" ] && echo "YES" || echo "NO")"
echo "========================================"
echo ""

# Export experiment name
export HYPERMEM_EXPERIMENT_NAME="$EXPERIMENT_NAME"

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY RUN: Would evaluate experiment '$EXPERIMENT_NAME'"
    echo ""
    echo "Command: python hypermem/main/eval.py --stages 6"
    echo ""
    echo "Outputs:"
    echo "  - $EXPERIMENT_PATH/judged.json (LLM evaluation results)"
    exit 0
fi

# ===== Activate conda =====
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
echo ""

# ===== Run evaluation =====
cd "$PROJECT_ROOT"

echo "Running stage 6 (LLM-as-judge evaluation)..."
echo ""

if python hypermem/main/eval.py --stages 6; then
    echo ""
    echo "========================================"
    echo "✓ Evaluation complete!"
    echo "========================================"
    echo ""
    echo "Results file: $EXPERIMENT_PATH/judged.json"
    echo "View results: bash scripts/view_metrics.sh"
    exit 0
else
    echo ""
    echo "❌ Evaluation failed"
    exit 1
fi
