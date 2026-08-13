#!/bin/bash
# HyperMem Metrics Viewer
# Pretty-prints evaluation metrics from experiment results
# Usage:
#   bash scripts/view_metrics.sh                    # View latest experiment metrics
#   bash scripts/view_metrics.sh --experiment name  # View specific experiment metrics
#   bash scripts/view_metrics.sh --list             # List all experiments

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="$PROJECT_ROOT/results"
EXPERIMENT_NAME=""
LIST_ONLY=0

# Parse arguments
while [ $# -gt 0 ]; do
    case $1 in
        --experiment)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --list)
            LIST_ONLY=1
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: bash scripts/view_metrics.sh [--experiment <name>] [--list]"
            exit 1
            ;;
    esac
done

# ===== Helper function =====
print_metrics() {
    local exp_path="$1"
    local exp_name="$2"

    if [ ! -d "$exp_path" ]; then
        echo "ERROR: Experiment not found: $exp_name"
        return 1
    fi

    echo "========================================"
    echo "  Experiment: $exp_name"
    echo "========================================"
    echo ""

    # Check for different output files
    if [ -f "$exp_path/judged.json" ]; then
        echo "📊 Evaluation Results (judged.json):"
        echo "---"
        if command -v jq &> /dev/null; then
            # Format with jq if available
            jq '.' "$exp_path/judged.json" | head -100
        else
            # Fallback to python pretty-print
            python -m json.tool "$exp_path/judged.json" 2>/dev/null | head -100 || cat "$exp_path/judged.json"
        fi
        echo ""
    fi

    if [ -f "$exp_path/retrieval_logs.json" ]; then
        echo "📝 Retrieval Logs:"
        echo "---"
        if command -v jq &> /dev/null; then
            jq 'length' "$exp_path/retrieval_logs.json" 2>/dev/null | xargs -I {} echo "Total queries: {}"
        else
            echo "Total entries: $(wc -l < "$exp_path/retrieval_logs.json")"
        fi
        echo ""
    fi

    if [ -f "$exp_path/responses.json" ]; then
        echo "💬 Generated Responses:"
        echo "---"
        if command -v jq &> /dev/null; then
            jq 'keys | length' "$exp_path/responses.json" 2>/dev/null | xargs -I {} echo "Total responses: {}"
        else
            echo "Total entries: $(wc -l < "$exp_path/responses.json")"
        fi
        echo ""
    fi

    if [ -f "$exp_path/search_results.json" ]; then
        echo "🔍 Search Results:"
        echo "---"
        if command -v jq &> /dev/null; then
            jq 'keys | length' "$exp_path/search_results.json" 2>/dev/null | xargs -I {} echo "Total searches: {}"
        else
            echo "Total entries: $(wc -l < "$exp_path/search_results.json")"
        fi
        echo ""
    fi

    # List extracted artifacts
    echo "📦 Extracted Artifacts:"
    echo "---"
    for subdir in episodes topics facts; do
        if [ -d "$exp_path/$subdir" ]; then
            count=$(find "$exp_path/$subdir" -type f -name "*.json" 2>/dev/null | wc -l)
            echo "  $subdir: $count files"
        fi
    done
    echo ""

    echo "📍 Experiment Path: $exp_path"
    echo "========================================"
}

# ===== Main logic =====
if [ ! -d "$RESULTS_DIR" ] || [ -z "$(ls -A "$RESULTS_DIR")" ]; then
    echo "ERROR: No experiments found in $RESULTS_DIR"
    echo "Run training first: bash scripts/train_baseline.sh"
    exit 1
fi

if [ $LIST_ONLY -eq 1 ]; then
    echo "========================================"
    echo "  Available Experiments"
    echo "========================================"
    echo ""
    find "$RESULTS_DIR" -maxdepth 1 -type d ! -name "$RESULTS_DIR" -printf '%T@ %f\n' 2>/dev/null | sort -rn | while read -r timestamp name; do
        path="$RESULTS_DIR/$name"
        stages="1"
        if [ -f "$path/judged.json" ]; then
            stages="1-6 (evaluated)"
        elif [ -f "$path/responses.json" ]; then
            stages="1-5 (responses)"
        elif [ -f "$path/search_results.json" ]; then
            stages="1-4 (retrieval)"
        fi

        date=$(date -d "@${timestamp%.*}" "+%Y-%m-%d %H:%M:%S" 2>/dev/null || echo "unknown")
        printf "  %-30s %s [stages %s]\n" "$name" "$date" "$stages"
    done
    echo ""
    exit 0
fi

# Find latest experiment if not specified
if [ -z "$EXPERIMENT_NAME" ]; then
    EXPERIMENT_NAME=$(find "$RESULTS_DIR" -maxdepth 1 -type d ! -name "$RESULTS_DIR" -printf '%T@ %f\n' 2>/dev/null | sort -rn | head -1 | awk '{print $2}')
fi

# Print metrics
print_metrics "$RESULTS_DIR/$EXPERIMENT_NAME" "$EXPERIMENT_NAME"
