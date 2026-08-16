# HyperMem Setup and Getting Started

This guide covers installation, configuration, and running your first HyperMem experiment.

## Prerequisites

- Python 3.11 or 3.12 (3.12 recommended for performance)
- conda or mamba
- CUDA 12.1 (for local model serving; optional if using OpenRouter API)
- Git

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<org>/HyperMem.git
cd HyperMem
```

### 2. Create Conda Environment

HyperMem uses the unified `caimms` environment shared across all C-AIMMS components:

```bash
# Create environment
conda create -n caimms python=3.11.15 -y
conda activate caimms
```

### 3. Install HyperMem

From the repository root (C-AIMMS), install with HyperMem extras:

```bash
# HyperMem + core components
pip install -e '.[hypermem]'

# Or include other components (MemOCR, IterRet):
# pip install -e '.[hypermem,memocr,iterret]'
```

This installs dependencies for HyperMem:

- Config: hydra-core, omegaconf
- LLM: openai, aiohttp, requests
- NLP: nltk, rank-bm25, json-repair
- ML: torch, transformers, sentence-transformers
- Evaluation: rouge-score, bert-score, scipy
- Tracking: wandb

### 4. Configure Environment Variables

Create a `.env` file at the repository root:

```bash
# Required: LLM API key (if using OpenRouter)
OPENROUTER_API_KEY=sk-...

# Optional: Local model endpoints (if running local models)
EMBEDDING_BASE_URL=http://localhost:11810/v1
RERANKER_BASE_URL=http://localhost:12810
VLLM_BASE_URL=http://localhost:8000/v1

# Optional: Data and output directories
HYPERMEM_DATA_DIR=./data
HYPERMEM_OUTPUT_DIR=./results
```

Do NOT commit `.env` to version control. It's already in `.gitignore`.

## Minimal Quickstart

Run a complete pipeline with default configuration:

```bash
# Activate environment
conda activate caimms

# Run full pipeline (stages 1-6)
python -m hypermem.main.eval

# Or run only retrieval and evaluation (assumes extraction/indexing complete)
python -m hypermem.main.eval --start 4
```

Expected output:

- Logs to stdout with INFO level messages
- Results written to `results/HyperMem-v3.../`
- Final evaluation in `results/HyperMem-v3.../judged.json`

## Running with Custom Configuration

### Override Individual Parameters

```bash
# Disable reranking (faster, lower accuracy)
export HYPERMEM_USE_RERANKER=false

# Adjust retrieval top-k (affects accuracy and speed)
export HYPERMEM_TOPIC_TOP_K=12
export HYPERMEM_EPISODE_TOP_K=20
export HYPERMEM_FACT_TOP_K=25

# Run pipeline
python -m hypermem.main.eval
```

### Create an Experiment Preset

```bash
# Create a high-recall configuration
export HYPERMEM_EXPERIMENT_NAME="HighRecall"
export HYPERMEM_INITIAL_CANDIDATES=200
export HYPERMEM_TOPIC_TOP_K=20
export HYPERMEM_EPISODE_TOP_K=30
export HYPERMEM_FACT_TOP_K=40

# Run pipeline
python -m hypermem.main.eval
```

## Using Local Models (Optional)

To use local models instead of OpenRouter API:

### 1. Start Embedding Service

```bash
# Start Qwen3-Embedding-4B on GPUs 0-3
bash scripts/serve_embedding.sh

# Service available at: http://localhost:11810/v1/embeddings
```

### 2. Start Reranker Service

```bash
# Start Qwen3-Reranker-4B on GPUs 4-7
bash scripts/serve_reranker.sh

# Service available at: http://localhost:12810/rerank
```

### 3. Start LLM Service (Optional)

```bash
# Start Qwen3-30B on GPUs 8-11
bash scripts/serve_vllm.sh

# Service available at: http://localhost:8000/v1/completions
```

### 4. Configure HyperMem

```bash
export EMBEDDING_BASE_URL=http://localhost:11810/v1
export RERANKER_BASE_URL=http://localhost:12810
export VLLM_BASE_URL=http://localhost:8000/v1
export HYPERMEM_LLM_SERVICE=vllm

python -m hypermem.main.eval
```

## Pipeline Stages

HyperMem runs as a 6-stage pipeline. You can run all or specific stages:

| Stage | Name                  | Purpose                                     | Duration   |
| ----- | --------------------- | ------------------------------------------- | ---------- |
| 1     | Memory Extraction     | Detect episode boundaries, extract episodes | ~5-10 min  |
| 2     | Hypergraph Extraction | Extract topics, facts, build hypergraph     | ~10-15 min |
| 3     | Index Building        | Build BM25 and vector indices               | ~5 min     |
| 4     | Hypergraph Retrieval  | Retrieve top-k topics, episodes, facts      | ~20 min    |
| 5     | Response Generation   | Generate answers via LLM                    | ~30 min    |
| 6     | Evaluation            | LLM-as-judge evaluation                     | ~30 min    |

**Run specific stages:**

```bash
# Run only stages 1-3 (extraction and indexing)
python -m hypermem.main.eval --stages 1 2 3

# Run only stages 4-6 (retrieval and evaluation)
python -m hypermem.main.eval --stages 4 5 6

# Run from stage 4 onward
python -m hypermem.main.eval --start 4

# Run up to stage 3
python -m hypermem.main.eval --end 3
```

## Data Format

HyperMem expects input data at `data/locomo10.json` (default).

**Format:**

```json
{
  "conversations": [
    {
      "conversation_id": "conv_001",
      "turns": [
        {
          "speaker": "user",
          "text": "...",
          "timestamp": "2026-01-01T10:00:00Z"
        },
        {
          "speaker": "assistant",
          "text": "...",
          "timestamp": "2026-01-01T10:00:05Z"
        }
      ]
    }
  ]
}
```

Or provide a custom dataset path:

```bash
export HYPERMEM_DATASET_PATH=/path/to/custom/data.json
python -m hypermem.main.eval
```

## Troubleshooting

### Common Issues and Solutions

**Error: "Cannot find module hypermem"**

```bash
# Make sure you're in the project root
cd /path/to/HyperMem

# Reinstall in development mode
pip install -e .
```

**Error: "OPENROUTER_API_KEY not set"**

```bash
# Add to .env file
echo "OPENROUTER_API_KEY=sk-..." >> .env

# Or set via environment variable
export OPENROUTER_API_KEY=sk-...
```

**Error: "embedding service returned 500"**

```bash
# Check service is running
curl -X GET http://localhost:11810/v1/models

# Or check logs
# For vLLM: look at terminal where you ran serve_embedding.sh
```

**Error: "Connection refused" (local services):**

```bash
# Make sure services are running in separate terminals
bash scripts/serve_embedding.sh    # Terminal 1
bash scripts/serve_reranker.sh     # Terminal 2

# Then run HyperMem in Terminal 3
python -m hypermem.main.eval
```

**High memory usage or OOM errors:**

- Reduce batch sizes (if adjustable in extraction stages)
- Reduce `HYPERMEM_INITIAL_CANDIDATES` (speeds up retrieval)
- Run stages in sequence, not in parallel
- Process smaller subsets of the dataset first

**Slow inference from local models:**

- Check GPU utilization: `nvidia-smi`
- Increase batch size in model servers
- Use quantized models: `gpt4all-q4_k_m` instead of full precision
- Consider using OpenRouter API instead

### Offline Mode (No Internet)

If running offline (e.g., local model serving only):

```bash
# Set dummy API key
export OPENROUTER_API_KEY=unused

# Make sure local services are running
bash scripts/serve_embedding.sh
bash scripts/serve_reranker.sh

# Configure to skip LLM stages if offline
export HYPERMEM_LLM_SERVICE=vllm
export VLLM_BASE_URL=http://localhost:8000/v1

# Run stages 1-3 only (no LLM stages 4-6)
python -m hypermem.main.eval --end 3
```

### Verifying Installation

Check that all components are installed correctly:

```bash
python3 << 'EOF'
# Test imports
try:
    import torch
    print(f"PyTorch: {torch.__version__}")

    import transformers
    print(f"Transformers: {transformers.__version__}")

    import sentence_transformers
    print(f"Sentence Transformers: {sentence_transformers.__version__}")

    from hypermem.config import ExperimentConfig
    print(f"HyperMem: configured, experiment name = {ExperimentConfig.experiment_name}")

    print("\nAll dependencies installed successfully!")
except ImportError as e:
    print(f"Missing dependency: {e}")
EOF
```

## Development Setup

### Running Tests

```bash
pytest tests/
pytest tests/ -v                  # Verbose output
pytest tests/test_config.py       # Run specific test file
```

### Code Quality

```bash
# Format code with black
black hypermem/

# Lint with flake8
flake8 hypermem/ --max-line-length=100

# Type checking with mypy
mypy hypermem/ --ignore-missing-imports
```

### Building Documentation

```bash
# View this documentation in markdown
cat SETUP.md
cat hypermem/config/README.md
cat hypermem/config/experiments/README.md
```

## Project Structure

```
HyperMem/
├── hypermem/
│   ├── config.py                 # Configuration class
│   ├── config/                   # Configuration guides
│   │   ├── README.md             # Config reference
│   │   └── experiments/
│   │       └── README.md         # Creating experiment variants
│   ├── types.py                  # Data types (Episode, Topic, Fact)
│   ├── structure.py              # Hypergraph structures
│   ├── extractors/               # LLM-driven extraction
│   ├── llm/                      # LLM and embedding clients
│   ├── prompts/                  # Prompt templates
│   ├── utils/                    # Utility functions
│   └── main/                     # Pipeline stages
│       ├── eval.py               # Pipeline orchestrator
│       ├── stage1_memory_extraction.py
│       ├── stage2_hypergraph_extraction.py
│       ├── stage3_hypergraph_index.py
│       ├── stage4_hypergraph_retrieval.py
│       ├── stage5_response.py
│       └── stage6_eval.py
├── scripts/
│   ├── run_eval.sh               # Full pipeline runner
│   ├── serve_embedding.sh        # Embedding service
│   ├── serve_reranker.sh         # Reranker service
│   └── serve_vllm.sh             # LLM service
├── data/                         # Input datasets
├── results/                      # Experiment outputs
├── tests/                        # Test suite
├── requirements.txt              # Python dependencies
├── SETUP.md                      # This file
├── README.md                     # Project overview
└── LICENSE
```

## Next Steps

1. **Learn Configuration**: Read [Configuration Guide](hypermem/config/README.md) to understand all configuration options.

2. **Run Your First Experiment**: Execute the quickstart command above and check the results.

3. **Create an Experiment Variant**: Follow [Experiment Configuration](hypermem/config/experiments/README.md) to create a custom preset.

4. **Reproduce Paper Results**: Use the LoCoMo benchmark configuration (see config guide).

5. **Debug and Tune**: Use stage selection (`--start`, `--end`, `--stages`) to iterate quickly on specific pipeline stages.

## Performance Tuning Tips

- **Faster iteration**: Use `--start 4` to reuse extraction/indexing, only rerun retrieval
- **Lower memory**: Reduce `HYPERMEM_INITIAL_CANDIDATES` from 100 to 50
- **Higher accuracy**: Increase `HYPERMEM_TOPIC_TOP_K`, `HYPERMEM_EPISODE_TOP_K`, `HYPERMEM_FACT_TOP_K`
- **Faster retrieval**: Disable reranking: `export HYPERMEM_USE_RERANKER=false`
- **Parallel LLM calls**: Increase `max_concurrent_requests` (default 10)

## Support and Documentation

- [Configuration Reference](hypermem/config/README.md) — All configuration options
- [Experiment Configuration](hypermem/config/experiments/README.md) — Creating experiment variants
- [Project README](README.md) — Method overview and paper results
- Issue Tracker: Report bugs or request features
- Discussions: Ask questions or discuss approaches

## Citation

If HyperMem is useful in your research, please cite:

```bibtex
@inproceedings{yue2026hypermem,
  title     = {HyperMem: Hypergraph Memory for Long-Term Conversations},
  author    = {Yue, Juwei and Hu, Chuanrui and Sheng, Jiawei and Zhou, Zuyi and Zhang, Wenyuan and Liu, Tingwen and Guo, Li and Deng, Yafeng},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2026}
}
```
