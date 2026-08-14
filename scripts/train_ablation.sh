#!/bin/bash
# HyperMem Ablation Study Training
# Runs multiple experimental configurations to evaluate different settings
# Usage:
#   bash scripts/train_ablation.sh                  # Run all ablations
#   bash scripts/train_ablation.sh --dry-run        # Show what would run
#   bash scripts/train_ablation.sh --config custom  # Run specific ablation set

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DRY_RUN=${DRY_RUN:-0}
CONFIG_SET="default"

# Parse arguments
for arg in "$@"; do
    case $arg in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --config)
            CONFIG_SET="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: bash scripts/train_ablation.sh [--dry-run] [--config <set>]"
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

# ===== Define ablation configurations =====
# Format: "experiment_name|use_reranker|initial_candidates|topic_top_k|episode_top_k|fact_top_k"

declare -a ABLATIONS_DEFAULT=(
    "baseline|false|100|15|25|30"
    "no-reranker|false|100|15|25|30"
    "larger-candidates|false|200|15|25|30"
    "smaller-candidates|false|50|15|25|30"
    "relaxed-retrieval|false|100|20|30|40"
    "strict-retrieval|false|100|10|15|20"
)

# Custom ablation set for extended experiments
declare -a ABLATIONS_CUSTOM=(
    "baseline|false|100|15|25|30"
    "no-reranker|false|100|15|25|30"
    "with-reranker|true|100|15|25|30"
    "large-pool|false|300|20|35|45"
    "small-pool|false|50|8|12|15"
    "balanced|false|150|12|20|25"
)

# Select ablation set
case $CONFIG_SET in
    default)
        declare -n ABLATIONS=ABLATIONS_DEFAULT
        ;;
    custom)
        declare -n ABLATIONS=ABLATIONS_CUSTOM
        ;;
    *)
        echo "Unknown config set: $CONFIG_SET"
        echo "Available: default, custom"
        exit 1
        ;;
esac

# ===== Prepare environment =====
echo "========================================"
echo "  HyperMem Ablation Study"
echo "========================================"
echo "  Config set:  $CONFIG_SET"
echo "  Ablations:   ${#ABLATIONS[@]}"
echo "  Dry run:     $([ "$DRY_RUN" = "1" ] && echo "YES" || echo "NO")"
echo "========================================"
echo ""

# List ablations
echo "Planned ablations:"
for i in "${!ABLATIONS[@]}"; do
    IFS='|' read -r name rerank candidates topic episode fact <<< "${ABLATIONS[$i]}"
    echo "  $(($i + 1)). $name (C=$candidates T=$topic E=$episode F=$fact reranker=$rerank)"
done
echo ""

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY RUN: Ablations listed above would execute"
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

# ===== Run ablations =====
cd "$PROJECT_ROOT"

TOTAL=${#ABLATIONS[@]}
COMPLETED=0
FAILED=0

for i in "${!ABLATIONS[@]}"; do
    IFS='|' read -r name rerank candidates topic episode fact <<< "${ABLATIONS[$i]}"
    STEP=$(($i + 1))

    echo "========================================"
    echo "  Ablation $STEP/$TOTAL: $name"
    echo "========================================"

    # Export configuration
    export HYPERMEM_EXPERIMENT_NAME="$name"
    export HYPERMEM_USE_RERANKER="$rerank"
    export HYPERMEM_INITIAL_CANDIDATES="$candidates"
    export HYPERMEM_TOPIC_TOP_K="$topic"
    export HYPERMEM_EPISODE_TOP_K="$episode"
    export HYPERMEM_FACT_TOP_K="$fact"

    # Run the ablation (stages 1-5: extraction through response, no evaluation)
    CMD="python hypermem/main/eval.py --start 1 --end 5"

    if eval "$CMD"; then
        echo "✓ Ablation $STEP: $name completed"
        ((COMPLETED++))
    else
        echo "❌ Ablation $STEP: $name failed"
        ((FAILED++))
    fi

    echo ""
done

# ===== Summary =====
echo "========================================"
echo "  Ablation Study Summary"
echo "========================================"
echo "  Total:     $TOTAL"
echo "  Completed: $COMPLETED"
echo "  Failed:    $FAILED"
echo "========================================"

if [ $FAILED -eq 0 ]; then
    echo "✓ All ablations completed successfully!"
    echo ""
    echo "Results saved to: $PROJECT_ROOT/results/"
    echo "Compare results with: bash scripts/eval_latest.sh"
    exit 0
else
    echo "❌ Some ablations failed"
    exit 1
fi
