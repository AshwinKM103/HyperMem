.PHONY: help setup dev train-baseline train-ablation eval-latest view-metrics test clean

# Default target
help:
	@echo "========================================"
	@echo "  HyperMem Development Commands"
	@echo "========================================"
	@echo ""
	@echo "Setup & Environment:"
	@echo "  make setup               One-time local development setup"
	@echo "  make dev                 Activate conda environment"
	@echo ""
	@echo "Training:"
	@echo "  make train-baseline      Run baseline training (stages 1-5)"
	@echo "  make train-ablation      Run ablation study with multiple configs"
	@echo ""
	@echo "Evaluation & Metrics:"
	@echo "  make eval-latest         Evaluate most recent experiment"
	@echo "  make view-metrics        View metrics from latest experiment"
	@echo "  make list-experiments    List all saved experiments"
	@echo ""
	@echo "Testing & Validation:"
	@echo "  make test                Run test suite"
	@echo "  make lint                Run linter (ruff)"
	@echo "  make format              Format code (ruff format)"
	@echo ""
	@echo "Model Services (optional):"
	@echo "  make serve-embedding     Start embedding model server (GPU 0-3, port 11810)"
	@echo "  make serve-reranker      Start reranker model server (GPU 4-7, port 12810)"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean               Remove __pycache__ and .pytest_cache"
	@echo ""

# ===== Setup =====
setup:
	bash scripts/setup_local.sh

dev:
	@if command -v conda &> /dev/null; then \
		eval "$$(conda shell.bash hook)" && conda activate hypermem && bash; \
	else \
		echo "ERROR: conda not found"; \
		exit 1; \
	fi

# ===== Training =====
train-baseline:
	bash scripts/train_baseline.sh

train-ablation:
	bash scripts/train_ablation.sh

train-ablation-dry:
	bash scripts/train_ablation.sh --dry-run

# ===== Evaluation =====
eval-latest:
	bash scripts/eval_latest.sh

view-metrics:
	bash scripts/view_metrics.sh

list-experiments:
	bash scripts/view_metrics.sh --list

# ===== Testing =====
test:
	@echo "Running pytest..."
	@pytest tests/ -v --tb=short

test-fast:
	@echo "Running fast tests..."
	@pytest tests/ -v -m "not slow" --tb=short

# ===== Linting & Formatting =====
lint:
	@echo "Running ruff linter..."
	@ruff check hypermem/ tests/

format:
	@echo "Formatting code with ruff..."
	@ruff format hypermem/ tests/
	@echo "✓ Code formatted"

# ===== Model Services =====
serve-embedding:
	bash scripts/serve_embedding.sh

serve-reranker:
	bash scripts/serve_reranker.sh

# ===== Cleanup =====
clean:
	@echo "Cleaning up..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "✓ Cleaned"

# ===== Help targets =====
help-setup:
	@echo "Quick Start:"
	@echo "  1. make setup            Initialize local environment"
	@echo "  2. make train-baseline   Train baseline model"
	@echo "  3. make eval-latest      Evaluate results"
	@echo "  4. make view-metrics     View metrics"

help-training:
	@echo "Training workflows:"
	@echo "  make train-baseline      Single baseline run"
	@echo "  make train-ablation      Multiple ablations (default set)"
	@echo ""
	@echo "Configuration via .env.local:"
	@echo "  HYPERMEM_EXPERIMENT_NAME - experiment identifier"
	@echo "  HYPERMEM_USE_RERANKER - enable reranking (true/false)"
	@echo "  HYPERMEM_INITIAL_CANDIDATES - retrieval pool size"
	@echo "  HYPERMEM_TOPIC_TOP_K - keep top K topics"
	@echo "  HYPERMEM_EPISODE_TOP_K - keep top K episodes"
	@echo "  HYPERMEM_FACT_TOP_K - keep top K facts"

help-eval:
	@echo "Evaluation workflows:"
	@echo "  make eval-latest         Run LLM-as-judge on latest experiment"
	@echo "  make view-metrics        View results of latest experiment"
	@echo "  make list-experiments    List all saved experiments"
	@echo ""
	@echo "Edit .env.local to configure API keys for evaluation:"
	@echo "  OPENAI_API_KEY or OPENROUTER_API_KEY"
