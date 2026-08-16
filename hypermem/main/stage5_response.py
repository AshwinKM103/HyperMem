"""
Stage 5: Natural Language Response Generation from Retrieved Context.

Generates natural language answers to user queries using the facts, episodes, and
topics retrieved by Stage 4. Leverages an LLM with task-specific prompts to synthesize
coherent answers grounded in retrieved hypergraph context.

The stage:

1. Reads retrieved facts with metadata from Stage 4
2. Formats retrieved facts and context into a prompt
3. Calls LLM with answer generation prompt
4. Parses and validates generated answers
5. Formats responses with source attribution
6. Persists answers for evaluation

Answer generation:
    query + retrieved facts → prompt construction → LLM call → parsing → response with sources

Key components:
    - ANSWER_PROMPT_NEMORI: Prompt template for answer generation
    - LLM call with configurable temperature and token limits
    - Source attribution and confidence scoring
    - Answer validation and formatting

Outputs:
    - Natural language answers to queries
    - Source facts with retrieval scores
    - Answer confidence and metadata
    - Results formatted for evaluation stage

See also:
    - hypermem.prompts.answer_prompts: Prompt templates
    - Stage 6 evaluates answer quality
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from time import time
from typing import Any

import pandas as pd
from openai import AsyncOpenAI
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from hypermem.config import ExperimentConfig
from hypermem.prompts.answer_prompts import (
    ANSWER_PROMPT_NEMORI,
    ANSWER_PROMPT_NEMORI_COT,
)
from hypermem.utils.logger import StructuredLogger

console = Console()
logger = StructuredLogger(__name__)


async def locomo_response(
    llm_client: AsyncOpenAI,
    llm_config: dict[str, Any],
    context: str,
    question: str,
    experiment_config: ExperimentConfig,
) -> tuple[str, dict[str, Any]]:
    if experiment_config.answer_type == "cot":
        prompt = ANSWER_PROMPT_NEMORI_COT.format(
            context=context,
            question=question,
        )
    else:
        prompt = ANSWER_PROMPT_NEMORI.format(
            context=context,
            question=question,
        )
    
    # Initialize result and token usage
    result = ""
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    
    for i in range(experiment_config.llm_max_retries):
        try:
            response = await llm_client.chat.completions.create(
                model=llm_config["model"],
                messages=[
                    {"role": "system", "content": prompt},
                ],
                # temperature=llm_config["temperature"],
                temperature=0,
                # max_tokens=llm_config["max_tokens"],
                max_tokens=4096,
            )
            result = response.choices[0].message.content or ""
            # Record token usage
            if hasattr(response, 'usage') and response.usage:
                token_usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            if experiment_config.answer_type == "cot":
                # Fix: Check if "FINAL ANSWER:" is present to avoid list index out of range
                parts = result.split("FINAL ANSWER:")
                if len(parts) > 1:
                    result = parts[1].strip()
                else:
                    # If "FINAL ANSWER:" is not found, log a warning and retry
                    logger.warn(f"Warning: 'FINAL ANSWER:' not found in response (attempt {i+1}/{experiment_config.llm_max_retries})")
                    logger.info(f"Response preview: {result[:200]}...")
                    continue
            if result == "":
                continue
            break
        except Exception as e:
            logger.error(f"Error (attempt {i+1}/{experiment_config.llm_max_retries}): {e}")
            continue
    
    # If all retries fail, log a warning
    if result == "":
        logger.error(f"ERROR: All {experiment_config.llm_max_retries} attempts failed. Returning empty string.")
    
    return result, token_usage


async def process_qa(
    qa: dict[str, Any],
    search_result: dict[str, Any],
    oai_client: AsyncOpenAI,
    llm_config: dict[str, Any],
    experiment_config: ExperimentConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    start = time()
    query: str = qa.get("question", "")
    gold_answer = qa.get("answer")
    qa_category = qa.get("category")

    context: str = search_result.get("context", "")
    answer, token_usage = await locomo_response(
        oai_client, llm_config, context, query, experiment_config
    )

    response_duration_s = time() - start
    response_duration_ms = response_duration_s * 1000
    
    # Add duration to token_usage (in seconds)
    token_usage['duration'] = response_duration_s

    # Return response data and token_usage separately (token_usage is not saved to responses.json)
    response_data = {
        "question": query,
        "answer": answer,
        "category": qa_category,
        "golden_answer": gold_answer,
        "search_context": search_result.get("context", ""),
        "response_duration_ms": response_duration_ms,
        "search_duration_ms": search_result.get("duration_ms", 0),
    }
    return response_data, token_usage


async def main(search_path: str | Path, save_path: str | Path) -> None:
    logger.info("\n" + "="*80 + "")
    logger.info("Stage 5: Response Generation")
    logger.info("" + "="*80 + "\n")
    
    llm_config = ExperimentConfig.llm_config["openai"]
    experiment_config = ExperimentConfig()
    oai_client = AsyncOpenAI(
        api_key=llm_config["api_key"], base_url=llm_config["base_url"]
    )
    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    locomo_df = pd.read_json(data_dir / "locomo10.json")
    with open(search_path, encoding='utf-8') as file:
        locomo_search_results = json.load(file)

    num_users = 10
    
    logger.info(f"Number of conversations: {num_users}")
    logger.info(f"Answer type: {experiment_config.answer_type}\n")

    all_responses = {}
    
    # Concurrency settings
    max_concurrent_groups = 10  # Number of conversations processed simultaneously
    max_requests_per_group = 3  # Number of concurrent API requests per conversation (10 conversations x 3 = max 30 concurrent)
    group_semaphore = asyncio.Semaphore(max_concurrent_groups)
    
    # First collect matched pairs for all conversations
    all_groups_data = []
    for group_idx in range(num_users):
        qa_set = locomo_df["qa"].iloc[group_idx]
        qa_set_filtered = [qa for qa in qa_set if qa.get("category") != 5]

        group_id = f"locomo_exp_user_{group_idx}"
        search_results = locomo_search_results.get(group_id)

        matched_pairs = []
        for qa in qa_set_filtered:
            question = qa.get("question")
            matching_result = next(
                (result for result in search_results if result.get("query") == question), None
            )
            if matching_result:
                matched_pairs.append((qa, matching_result))
            else:
                logger.warn(f"[!] Conversation {group_idx}: No matching search result found - {question[:50]}...")
        
        all_groups_data.append((group_idx, group_id, matched_pairs))
    
    async def process_group_with_semaphore(
        group_idx: int,
        group_id: str,
        matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        progress: Progress,
        task_id: TaskID,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Conversation processing function with semaphore-based concurrency control"""
        async with group_semaphore:
            progress.start_task(task_id)
            progress.update(task_id, status="Processing")

            # Each conversation has its own request semaphore to limit its concurrency
            per_group_semaphore = asyncio.Semaphore(max_requests_per_group)

            async def process_single_qa(
                qa: dict[str, Any], search_result: dict[str, Any]
            ) -> tuple[dict[str, Any], dict[str, Any]]:
                async with per_group_semaphore:
                    return await process_qa(qa, search_result, oai_client, llm_config, experiment_config)
            
            # Create async tasks (each conversation has independent concurrency limits)
            tasks = [process_single_qa(qa, sr) for qa, sr in matched_pairs]
            
            # Process in parallel and update progress
            responses = []
            token_usages = []
            for coro in asyncio.as_completed(tasks):
                response_data, token_usage = await coro
                responses.append(response_data)
                token_usages.append(token_usage)
                progress.update(task_id, advance=1)
            
            progress.update(task_id, status="[green]Done[/green]")
            return (group_id, responses, token_usages)
    
    # Create progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.completed:>3}/{task.total:<3}"),  # Right-align completed count, left-align total
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        TextColumn("•"),
        TextColumn("[bold]{task.fields[status]}"),
        console=console,
        transient=False
    ) as progress:
        
        # Create progress tasks for each conversation
        coroutines = []
        for group_idx, group_id, matched_pairs in all_groups_data:
            task_id = progress.add_task(
                f"[cyan]Conv {group_idx}[/cyan]",
                total=len(matched_pairs),
                status="Waiting",
                start=False
            )
            coroutines.append(process_group_with_semaphore(group_idx, group_id, matched_pairs, progress, task_id))
        
        # Process all conversations in parallel
        results = await asyncio.gather(*coroutines, return_exceptions=True)

        # Collect results
        all_token_usages = {}  # group_id -> token_usages
        for result in results:
            if isinstance(result, tuple) and len(result) == 3:
                group_id, responses, token_usages = result
                all_responses[group_id] = responses
                all_token_usages[group_id] = token_usages
            elif isinstance(result, Exception):
                logger.error(f"[X] Processing exception: {result}")

    os.makedirs("data", exist_ok=True)

    logger.info(f"\nSaving response results to: {save_path}")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_responses, f, indent=2, ensure_ascii=False)

    # Save token statistics to token_stats directory
    token_stats_dir = Path(save_path).parent / "token_stats"
    token_stats_dir.mkdir(parents=True, exist_ok=True)
    
    # Summarize token usage by conversation
    per_conv_token_stats = {}  # conv_id -> token_stats
    total_response_token_stats = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0,
        'call_count': 0,
        'total_duration': 0.0
    }
    
    for group_id, token_usages in all_token_usages.items():
        # Extract conv_id from group_id, e.g., "locomo_exp_user_0" -> "0"
        conv_id = group_id.split("_")[-1]
        
        conv_token_stats = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'call_count': 0,
            'total_duration': 0.0
        }
        
        for token_usage in token_usages:
            prompt_tokens = token_usage.get('prompt_tokens', 0)
            completion_tokens = token_usage.get('completion_tokens', 0)
            duration = token_usage.get('duration', 0.0)
            
            conv_token_stats['prompt_tokens'] += prompt_tokens
            conv_token_stats['completion_tokens'] += completion_tokens
            conv_token_stats['total_tokens'] += prompt_tokens + completion_tokens
            conv_token_stats['call_count'] += 1
            conv_token_stats['total_duration'] += duration
            
            # Also accumulate to totals
            total_response_token_stats['prompt_tokens'] += prompt_tokens
            total_response_token_stats['completion_tokens'] += completion_tokens
            total_response_token_stats['total_tokens'] += prompt_tokens + completion_tokens
            total_response_token_stats['call_count'] += 1
            total_response_token_stats['total_duration'] += duration
        
        per_conv_token_stats[conv_id] = conv_token_stats
        
        # Update the token_stats_conv_*.json file for this conversation
        conv_stats_file = token_stats_dir / f"token_stats_conv_{conv_id}.json"
        if conv_stats_file.exists():
            try:
                with open(conv_stats_file, encoding="utf-8") as f:
                    conv_stats_data = json.load(f)
            except Exception:
                conv_stats_data = {"conv_id": conv_id}
        else:
            conv_stats_data = {"conv_id": conv_id}
        
        # Add response_generation field
        conv_stats_data['response_generation'] = conv_token_stats
        
        # Calculate total after stage4 ends (including all stages)
        total_stats = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'call_count': 0,
            'total_duration': 0.0
        }
        
        # Accumulate token statistics from all stages
        for stage_key in ['topic_extraction', 'fact_extraction', 'response_generation']:
            stage_stats = conv_stats_data.get(stage_key)
            if stage_stats:
                total_stats['prompt_tokens'] += stage_stats.get('prompt_tokens', 0)
                total_stats['completion_tokens'] += stage_stats.get('completion_tokens', 0)
                total_stats['total_tokens'] += stage_stats.get('total_tokens', 0)
                total_stats['call_count'] += stage_stats.get('call_count', 0)
                total_stats['total_duration'] += stage_stats.get('total_duration', 0.0)
        
        conv_stats_data['total'] = total_stats
        
        with open(conv_stats_file, "w", encoding="utf-8") as f:
            json.dump(conv_stats_data, f, ensure_ascii=False, indent=2)
    
    # Print token statistics
    logger.info("\nToken Usage:")
    logger.info(f"  prompt={total_response_token_stats['prompt_tokens']:,}, "
                  f"completion={total_response_token_stats['completion_tokens']:,}, "
                  f"total={total_response_token_stats['total_tokens']:,}, "
                  f"calls={total_response_token_stats['call_count']}")
    
    # Update summary.json
    summary_file = token_stats_dir / "summary.json"
    if summary_file.exists():
        try:
            with open(summary_file, encoding="utf-8") as f:
                summary_data = json.load(f)
        except Exception:
            summary_data = {}
    else:
        summary_data = {}
    
    # Add response_generation to token_usage
    if 'token_usage' not in summary_data:
        summary_data['token_usage'] = {}
    
    summary_data['token_usage']['response_generation'] = total_response_token_stats
    
    # Calculate summary total after stage4 ends (including all stages)
    summary_total = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0,
        'call_count': 0,
        'total_duration': 0.0
    }
    
    # Accumulate token statistics from all stages
    for stage_key in ['topic_extraction', 'fact_extraction', 'response_generation']:
        stage_stats = summary_data['token_usage'].get(stage_key)
        if stage_stats:
            summary_total['prompt_tokens'] += stage_stats.get('prompt_tokens', 0)
            summary_total['completion_tokens'] += stage_stats.get('completion_tokens', 0)
            summary_total['total_tokens'] += stage_stats.get('total_tokens', 0)
            summary_total['call_count'] += stage_stats.get('call_count', 0)
            summary_total['total_duration'] += stage_stats.get('total_duration', 0.0)
    
    summary_data['token_usage']['total'] = summary_total
    
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)
    
    logger.debug(f"Token statistics updated to: {token_stats_dir}")

    logger.info("[SUCCESS] Response generation completed!")
    logger.info("" + "="*80 + "\n")


if __name__ == "__main__":
    config = ExperimentConfig()
    search_result_path = str(config.experiment_dir() / "search_results.json")
    save_path = config.experiment_dir() / "responses.json"
    
    asyncio.run(main(search_result_path, save_path))
