#!/usr/bin/env python3
"""
HyperMem End-to-End Evaluation Pipeline Entry Point.

Orchestrates the complete evaluation workflow from memory extraction through
response generation and quality assessment. Executes pipeline stages sequentially
or in configurable subsets for flexible experiment design.

Pipeline stages:
    Stage 1: Memory extraction (episode boundary detection)
    Stage 2: Hypergraph extraction (topic aggregation and fact mining)
    Stage 3: Hypergraph indexing (BM25 and vector embeddings)
    Stage 4: Hierarchical retrieval (topic → episode → fact traversal)
    Stage 5: Response generation (LLM-based answer synthesis)
    Stage 6: Evaluation (quality metrics computation)

Usage:
    python eval.py                    # Run all stages
    python eval.py --start 3          # Start from stage 3
    python eval.py --end 4            # Run up to stage 4
    python eval.py --start 2 --end 5  # Run stages 2-5
    python eval.py --stages 1 3 5     # Run only specified stages (1, 3, 5)

Features:
    - Checkpoint-based recovery (resume from intermediate stages)
    - Configurable stage selection for partial experiments
    - Progress tracking with rich CLI output
    - Result aggregation and reporting

See also:
    - hypermem/main/stage1_memory_extraction.py
    - hypermem/main/stage2_hypergraph_extraction.py
    - hypermem/main/stage3_hypergraph_index.py
    - hypermem/main/stage4_hypergraph_retrieval.py
    - hypermem/main/stage5_response.py
    - hypermem/main/stage6_eval.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from hypermem.utils.logger import StructuredLogger

# Get the current directory
EVAL_DIR = Path(__file__).parent.absolute()

logger = StructuredLogger(__name__)


def get_stage_info() -> dict[int, dict[str, str]]:
    """Get information for each stage.

    ``module`` is the importable module path used to invoke the stage via
    ``python -m`` (see run_stage()). This replaces the previous approach of
    running the stage as a bare script path, which relied on each stage file
    doing its own ``sys.path.insert()`` to make the ``hypermem`` package
    importable.
    """
    return {
        1: {
            "name": "Memory Extraction",
            "module": "hypermem.main.stage1_memory_extraction",
            "description": "Detect episode boundaries in conversations and extract Episodes",
        },
        2: {
            "name": "Hypergraph Extraction",
            "module": "hypermem.main.stage2_hypergraph_extraction",
            "description": "Extract hypergraph structure from Episodes (Episode -> Topic -> Fact)",
        },
        3: {
            "name": "Index Building",
            "module": "hypermem.main.stage3_hypergraph_index",
            "description": "Build BM25 and vector retrieval indexes",
        },
        4: {
            "name": "Hypergraph Retrieval",
            "module": "hypermem.main.stage4_hypergraph_retrieval",
            "description": "Perform hypergraph retrieval to obtain relevant memories",
        },
        5: {
            "name": "Response Generation",
            "module": "hypermem.main.stage5_response",
            "description": "Generate answers based on retrieval results",
        },
        6: {
            "name": "Evaluation",
            "module": "hypermem.main.stage6_eval",
            "description": "Evaluate the quality of generated answers",
        },
    }


def run_stage(stage_num: int, stage_info: dict[str, str]) -> bool:
    """
    Run a single stage

    Args:
        stage_num: Stage number
        stage_info: Stage information

    Returns:
        Whether the stage succeeded
    """
    module_name = stage_info["module"]
    module_file = EVAL_DIR / f"{module_name.rsplit('.', 1)[-1]}.py"

    if not module_file.exists():
        logger.info(f"  ❌ Stage module not found: {module_file}")
        return False

    logger.info(f"\n{'='*60}")
    logger.info(f"📍 Stage {stage_num}: {stage_info['name']}")
    logger.info(f"   {stage_info['description']}")
    logger.info(f"   Module: {module_name}")
    logger.info(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Clear pycache before running to avoid stale config
        import shutil
        pycache_dir = EVAL_DIR.parent / "__pycache__"
        if pycache_dir.exists():
            shutil.rmtree(pycache_dir)

        # Print resolved experiment name for debugging
        env_name = os.environ.get("HYPERMEM_EXPERIMENT_NAME", "(default)")
        logger.info(f"   Env: HYPERMEM_EXPERIMENT_NAME={env_name}")

        # Run the stage as a module (python -m hypermem.main.stageN...), inheriting
        # env vars. Using -m (rather than a bare script path) means the stage's own
        # imports resolve via the installed/repo-root package structure, with no
        # need for the stage file to mutate sys.path itself.
        subprocess.run(
            [sys.executable, "-m", module_name],
            cwd=str(EVAL_DIR.parent.parent),
            env=os.environ.copy(),
            check=True,
        )
        
        elapsed = time.time() - start_time
        logger.info(f"\n✅ Stage {stage_num} completed (elapsed: {elapsed:.1f}s)")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        logger.error(f"\n❌ Stage {stage_num} failed (elapsed: {elapsed:.1f}s)")
        logger.error(f"   Error code: {e.returncode}")
        return False
        
    except Exception as e:
        elapsed = time.time() - start_time
        logger.info(f"\n❌ Stage {stage_num} exception (elapsed: {elapsed:.1f}s)")
        logger.error(f"   Error: {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HyperMem Full Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python eval.py                    # Run full pipeline (stage 1-5)
  python eval.py --start 3          # Start running from stage 3
  python eval.py --end 3            # Run up to stage 3
  python eval.py --start 2 --end 4  # Run stages 2-4
  python eval.py --stages 1 3 5     # Run only specified stages
  python eval.py --list             # List all stages
        """
    )
    
    parser.add_argument(
        "--start", "-s",
        type=int,
        default=1,
        help="Starting stage (default: 1)"
    )
    
    parser.add_argument(
        "--end", "-e", 
        type=int,
        default=6,
        help="Ending stage (default: 6)"
    )
    
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        help="Specify stages to run (overrides --start/--end)"
    )
    
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all available stages"
    )
    
    parser.add_argument(
        "--continue-on-error", "-c",
        action="store_true",
        help="Continue running subsequent stages even if a stage fails"
    )
    
    args = parser.parse_args()
    
    stage_info = get_stage_info()
    
    # List all stages
    if args.list:
        logger.info("\n📋 Available Stages:")
        logger.info("-" * 60)
        for num, info in stage_info.items():
            logger.info(f"  Stage {num}: {info['name']}")
            logger.info(f"           {info['description']}")
            logger.info(f"           Script: {info['script']}")
            logger.info()
        return
    
    # Determine which stages to run
    if args.stages:
        stages_to_run = sorted([s for s in args.stages if s in stage_info])
    else:
        stages_to_run = [s for s in range(args.start, args.end + 1) if s in stage_info]
    
    if not stages_to_run:
        logger.info("❌ No valid stages to run")
        return
    
    # Print execution plan
    logger.info("\n" + "=" * 60)
    logger.info("🚀 HyperMem Evaluation Pipeline")
    logger.info("=" * 60)
    logger.info(f"📅 Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📋 Execution plan: Stage {', '.join(map(str, stages_to_run))}")
    logger.info("=" * 60)
    
    # Run each stage
    total_start = time.time()
    results: dict[int, bool] = {}
    
    for stage_num in stages_to_run:
        success = run_stage(stage_num, stage_info[stage_num])
        results[stage_num] = success
        
        if not success and not args.continue_on_error:
            logger.error(f"\n⚠️ Stage {stage_num} failed, aborting subsequent stages")
            logger.error("   Use --continue-on-error to continue running subsequent stages")
            break
    
    # Print summary
    total_elapsed = time.time() - total_start
    
    logger.info("\n" + "=" * 60)
    logger.info("📊 Execution Summary")
    logger.info("=" * 60)
    logger.info(f"⏱️  Total elapsed: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    logger.info()
    
    success_count = sum(1 for r in results.values() if r)
    fail_count = sum(1 for r in results.values() if not r)
    
    for stage_num, success in results.items():
        status = "✅ Success" if success else "❌ Failed"
        logger.info(f"   Stage {stage_num}: {status}")
    
    logger.info()
    logger.info(f"   Succeeded: {success_count}/{len(results)}")

    if fail_count > 0:
        logger.error(f"   Failed: {fail_count}/{len(results)}")
        sys.exit(1)
    else:
        logger.info("\n🎉 All stages completed successfully!")


if __name__ == "__main__":
    main()

