# Contributing to HyperMem

Thank you for your interest in contributing! This guide will help you get set up for development and submit your contributions.

## Quick Start for Contributors

### 1. Set up your development environment

```bash
git clone https://github.com/your-fork/HyperMem.git
cd HyperMem

# One-time setup (creates .env.local and project directories)
bash scripts/setup_local.sh

# Activate conda environment
conda activate hypermem
```

### 2. Create a feature branch

```bash
git checkout -b feature/your-feature-name
```

### 3. Make your changes and test

```bash
# Run tests
make test

# Run linter
make lint

# Format code
make format
```

### 4. Commit and push

```bash
git add your-changes/
git commit -m "type(scope): description"
git push origin feature/your-feature-name
```

### 5. Open a pull request

Include:
- Clear description of the change and why
- Link to any related issues
- Test plan (how to verify the change works)

---

## Development Workflow

### Running experiments

#### Baseline training
```bash
# Quick preview
bash scripts/train_baseline.sh --dry-run

# Run actual training (stages 1-5)
bash scripts/train_baseline.sh

# Or via Make
make train-baseline
```

#### Ablation studies
```bash
# Run default ablation set
make train-ablation

# Or with custom configurations
bash scripts/train_ablation.sh --config custom
```

#### Evaluation
```bash
# Evaluate the latest experiment
make eval-latest

# View metrics
make view-metrics

# List all experiments
make list-experiments

# Evaluate a specific experiment
bash scripts/eval_latest.sh --experiment exp-name
```

### Configuration

Edit `.env.local` to customize:
- `HYPERMEM_EXPERIMENT_NAME` — Experiment name
- `HYPERMEM_TOPIC_TOP_K`, `HYPERMEM_EPISODE_TOP_K`, `HYPERMEM_FACT_TOP_K` — Retrieval parameters
- `HYPERMEM_USE_RERANKER` — Enable/disable reranking
- Model endpoints and API keys

See `.env.example` for all options.

### Project structure

```
hypermem/
├── config.py              # Configuration and environment variables
├── types.py               # Data classes for Episode, Topic, Fact
├── structure.py           # Hypergraph implementation
├── extractors/            # LLM-driven extraction modules
├── llm/                   # LLM / embedding / reranker clients
├── prompts/               # Prompt templates
├── utils/                 # Utility functions
└── main/                  # Pipeline entry points (eval.py, stage1-6 scripts)

scripts/                   # Development and deployment scripts
├── setup_local.sh         # Local environment setup
├── train_baseline.sh      # Baseline training wrapper
├── train_ablation.sh      # Ablation study launcher
├── eval_latest.sh         # Evaluation helper
├── view_metrics.sh        # Metrics viewer
├── run_eval.sh            # Full pipeline (used for paper reproduction)
├── serve_embedding.sh     # Embedding model server
└── serve_reranker.sh      # Reranker model server

tests/                     # Test suite
data/                      # Datasets (LoCoMo-10, etc.)
results/                   # Experiment outputs (generated)
```

---

## Code Style

HyperMem follows Python best practices:

### Naming
- Variables and functions: `snake_case`
- Classes: `PascalCase`
- Constants: `UPPER_SNAKE_CASE`

### Formatting
The project uses **ruff** for linting and formatting:

```bash
# Check for issues
make lint

# Auto-format code
make format
```

### Type hints
Use type hints for clarity:

```python
def retrieve_facts(query: str, top_k: int = 30) -> List[Fact]:
    """Retrieve top-k facts matching the query."""
    pass
```

### Docstrings
Use docstrings for public APIs:

```python
def extract_episodes(dialogue: List[str]) -> List[Episode]:
    """Extract episodes from a dialogue stream.
    
    Args:
        dialogue: List of dialogue turns
        
    Returns:
        List of extracted episodes
    """
    pass
```

---

## Testing

### Run all tests
```bash
make test

# Run specific test
pytest tests/test_episode_extractor.py -v

# Run fast tests only
make test-fast
```

### Writing tests
- Place tests in `tests/` mirroring the source structure
- Use descriptive test names: `test_should_extract_episodes_from_dialogue`
- Aim for >80% coverage on new code

Example:
```python
def test_should_extract_episodes_from_dialogue():
    dialogue = ["Hello", "How are you?", "I'm doing well", "Great!"]
    episodes = extract_episodes(dialogue)
    
    assert len(episodes) > 0
    assert all(isinstance(e, Episode) for e in episodes)
```

---

## Debugging

### Enable debug logging
```bash
export LOG_LEVEL=DEBUG
bash scripts/train_baseline.sh
```

### Dry-run mode
Preview what a script will do without executing:
```bash
bash scripts/train_baseline.sh --dry-run
```

### Inspect experiment results
```bash
# List all experiments
make list-experiments

# View specific experiment
bash scripts/view_metrics.sh --experiment exp-name

# Browse results directory
ls -la results/exp-name/
```

---

## Common Tasks

### Adding a new configuration parameter

1. Add to `hypermem/config.py`:
   ```python
   class ExperimentConfig:
       my_new_param: str = os.environ.get("HYPERMEM_MY_PARAM", "default_value")
   ```

2. Document in `.env.example`:
   ```bash
   # Description of parameter
   HYPERMEM_MY_PARAM=default_value
   ```

3. Use in your code:
   ```python
   from hypermem.config import ExperimentConfig
   config = ExperimentConfig()
   value = config.my_new_param
   ```

### Adding a new extraction module

1. Create `hypermem/extractors/my_extractor.py`
2. Implement extraction logic with type hints
3. Add tests in `tests/test_my_extractor.py`
4. Update the pipeline in `hypermem/main/stage*.py` if needed

### Running the full pipeline manually

```bash
# Individual stages
python hypermem/main/stage1_memory_extraction.py
python hypermem/main/stage2_hypergraph_extraction.py
# ... stages 3-6

# Or via the orchestrator
python hypermem/main/eval.py --start 1 --end 6
```

---

## Performance & Metrics

### Understanding the metrics

Results are saved to `results/<experiment_name>/`:

| File | Contents |
|------|----------|
| `judged.json` | LLM-as-judge evaluation scores |
| `responses.json` | Generated answers |
| `retrieval_logs.json` | Retrieval pipeline logs |
| `search_results.json` | Search/ranking results |
| `episodes/`, `topics/`, `facts/` | Extracted hypergraph nodes |

### Viewing results

```bash
# Pretty-print latest results
make view-metrics

# Manually inspect
cat results/<exp-name>/judged.json | jq '.'
```

### Profiling

To identify performance bottlenecks:

```bash
# Add to your code
import time
start = time.time()
# ... code to profile
print(f"Elapsed: {time.time() - start:.2f}s")
```

---

## Troubleshooting

### Missing conda environment
```bash
conda create -n hypermem python=3.12 -y
conda activate hypermem
pip install -r requirements.txt
```

### Missing Python dependencies
```bash
pip install -r requirements.txt
```

### API key errors
Ensure your `.env.local` has `OPENROUTER_API_KEY` or `OPENAI_API_KEY`:
```bash
echo "OPENROUTER_API_KEY=sk-..." >> .env.local
```

### Model service errors
If using local embedding/reranker models:
```bash
# Terminal 1: Start embedding server
bash scripts/serve_embedding.sh

# Terminal 2: Start reranker server
bash scripts/serve_reranker.sh

# Ensure .env.local points to them
export EMBEDDING_BASE_URL=http://localhost:11810/v1
export RERANKER_BASE_URL=http://localhost:12810
```

### Tests failing
1. Check the error message carefully
2. Run with verbose output: `pytest -vv tests/`
3. Check if dependencies are installed: `pip install -r requirements.txt`
4. Try running a single test file: `pytest tests/test_*.py -v`

---

## Getting Help

- Check the [README.md](README.md) for project overview
- See [Configuration Guide](#configuration) for setup options
- Review existing issues and PRs for similar problems
- Open a new issue with:
  - Clear description of the problem
  - Steps to reproduce
  - Your environment (Python version, OS, conda env)
  - Error messages (full stack trace if available)

---

## Review Process

1. **Automated checks** must pass (tests, linting, type checking)
2. **Code review** by maintainers (typically within 2-3 days)
3. **Approval** before merging
4. **Merge** to main branch

### Making changes based on review

Address review comments and push new commits:
```bash
git add your-changes/
git commit -m "fix(scope): address review feedback"
git push origin feature/your-feature-name
```

---

## Citation

If you use HyperMem in your research, please cite:

```bibtex
@inproceedings{yue2026hypermem,
  title     = {HyperMem: Hypergraph Memory for Long-Term Conversations},
  author    = {Yue, Juwei and Hu, Chuanrui and Sheng, Jiawei and Zhou, Zuyi and Zhang, Wenyuan and Liu, Tingwen and Guo, Li and Deng, Yafeng},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2026}
}
```

---

Thank you for contributing to HyperMem!
