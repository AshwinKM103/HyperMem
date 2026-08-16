"""
Stage 1: Memory Extraction through Episode Boundary Detection.

Converts raw conversation data into temporally-grounded episodes with LLM-generated
summaries. An episode is a semantically cohesive conversation segment representing
a single event or topic. The stage:

1. Reads raw conversation data (messages, timestamps, participant IDs)
2. Detects episode boundaries (when a new topic/event begins)
3. Generates summaries for each episode via LLM
4. Constructs Episode data objects with metadata
5. Persists episodes for downstream topic aggregation

Data flow:
    raw conversations → boundary detection → memory generation → Episode objects → storage

Key classes:
    - ConvEpisodeExtractor: Implements boundary detection for conversation data
    - Episode: Represents a semantically cohesive conversation segment

Outputs:
    - Structured Episode objects with summaries (persisted to disk)
    - Episodes fed to Stage 2 (TopicExtractor) for topic aggregation

See also:
    - hypermem.extractors.episode_extractor: Episode extraction interface
    - hypermem.extractors.conv_episode_extractor: Conversation-specific implementation
"""

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from hypermem.config import ExperimentConfig
from hypermem.extractors.conv_episode_extractor import (
    ConvEpisodeExtractor,
    ConvEpisodeExtractRequest,
)
from hypermem.extractors.episode_extractor import RawData
from hypermem.llm.llm_provider import LLMProvider
from hypermem.types import Episode, RawDataType
from hypermem.utils.datetime_utils import (
    from_iso_format,
    get_now_with_timezone,
    to_iso_format,
)
from hypermem.utils.logger import StructuredLogger

console = Console()
logger = StructuredLogger(__name__)


# ==================== Data Loading ====================


def parse_locomo_timestamp(timestamp_str: str) -> datetime:
    """Parse LoCoMo timestamp format (e.g. '3:00 PM on 14 March, 2024') to datetime."""
    timestamp_str = timestamp_str.replace("\\s+", " ").strip()
    return datetime.strptime(timestamp_str, "%I:%M %p on %d %B, %Y")


def _build_message_from_locomo_entry(
    msg: dict,
    msg_index: int,
    session_key: str,
    session_time: datetime,
    conversation: dict,
    speaker_name_to_id: dict[str, str],
    con_id: int,
) -> dict:
    """
    Build a single normalized message dict from one raw LoCoMo session entry.

    Computes the message timestamp, assigns a stable speaker id, folds any
    image caption into the content, and copies over optional fields.
    """
    session_time_key = f"{session_key}_date_time"
    msg_timestamp = session_time + timedelta(seconds=msg_index * 30)
    iso_timestamp = to_iso_format(msg_timestamp)

    speaker_name = msg["speaker"]
    if speaker_name not in speaker_name_to_id:
        speaker_name_to_id[speaker_name] = (
            f"{speaker_name.lower().replace(' ', '_')}_{con_id}"
        )

    content = msg["text"]
    if msg.get("img_url"):
        blip_caption = msg.get("blip_caption", "an image")
        content = f"[{speaker_name} shared an image: {blip_caption}] {content}"

    message = {
        "speaker_id": speaker_name_to_id[speaker_name],
        "user_name": speaker_name,
        "speaker_name": speaker_name,
        "content": content,
        "timestamp": iso_timestamp,
        "original_timestamp": conversation[session_time_key],
        "dia_id": msg["dia_id"],
        "session": session_key,
    }
    for optional_field in ["img_url", "blip_caption", "query"]:
        if optional_field in msg:
            message[optional_field] = msg[optional_field]

    return message


def load_locomo_raw_data(locomo_data_path: str) -> dict[str, list]:
    """
    Load LoCoMo dataset and convert to message lists per conversation.

    Returns:
        Dict mapping conversation ID to list of message dicts
    """
    with open(locomo_data_path, encoding="utf-8") as f:
        data = json.load(f)

    raw_data_dict = {}
    conversations = [data[i]["conversation"] for i in range(len(data))]
    logger.info(f"   [INFO] Found {len(conversations)} conversations")

    for con_id, conversation in enumerate(conversations):
        messages = []
        session_keys = sorted(
            [
                key
                for key in conversation
                if key.startswith("session_") and not key.endswith("_date_time")
            ]
        )

        logger.info(f"   [INFO] Found {len(session_keys)} sessions")
        logger.info(
            f"   [INFO] Speakers: {conversation.get('speaker_a', 'Unknown')} & {conversation.get('speaker_b', 'Unknown')}"
        )

        speaker_name_to_id = {}
        for session_key in session_keys:
            session_messages = conversation[session_key]
            session_time_key = f"{session_key}_date_time"

            if session_time_key in conversation:
                session_time = parse_locomo_timestamp(conversation[session_time_key])

                for i, msg in enumerate(session_messages):
                    message = _build_message_from_locomo_entry(
                        msg,
                        i,
                        session_key,
                        session_time,
                        conversation,
                        speaker_name_to_id,
                        con_id,
                    )
                    messages.append(message)

        raw_data_dict[str(con_id)] = messages
        logger.info(f"   [SUCCESS] Converted {len(messages)} messages from {len(session_keys)} sessions")

    return raw_data_dict


def convert_conversation_to_raw_data_list(conversation: list) -> list[RawData]:
    return [RawData(content=msg, data_id=str(uuid.uuid4())) for msg in conversation]


# ==================== Episode Extraction ====================


async def episode_extraction_from_conversation(
    raw_data_list: list[RawData],
    llm_provider: LLMProvider = None,
    episode_extractor: ConvEpisodeExtractor = None,
    smart_mask: bool = True,
    conv_id: str = None,
    progress: Progress = None,
    task_id: int = None,
) -> list:
    """
    Run boundary detection on a conversation and extract Episodes.
    """
    if episode_extractor is None:
        episode_extractor = ConvEpisodeExtractor(llm_provider=llm_provider)

    episode_list = []
    speakers = {
        raw_data.content["speaker_id"]
        for raw_data in raw_data_list
        if isinstance(raw_data.content, dict) and "speaker_id" in raw_data.content
    }
    history_raw_data_list = []

    total_messages = len(raw_data_list)
    smart_mask_flag = False

    for idx, raw_data in enumerate(raw_data_list):
        if progress and task_id is not None:
            progress.update(task_id, completed=idx)

        if history_raw_data_list == [] or len(history_raw_data_list) == 1:
            history_raw_data_list.append(raw_data)
            continue

        if smart_mask and len(history_raw_data_list) > 5:
            smart_mask_flag = True
        else:
            smart_mask_flag = False

        request = ConvEpisodeExtractRequest(
            history_raw_data_list=history_raw_data_list,
            new_raw_data_list=[raw_data],
            user_id_list=list(speakers),
            smart_mask_flag=smart_mask_flag,
        )

        for i in range(5):
            try:
                result = await episode_extractor.extract_episode(request)
                break
            except Exception as e:
                logger.warn(
                    f"  [!] Conv-{conv_id} msg {idx}: retry {i + 1}/5: {e}"
                )
                if i == 4:
                    raise RuntimeError("Episode extraction failed after 5 retries")
                continue

        episode_result, status_result = result
        should_wait = status_result.should_wait if status_result is not None else True

        if episode_result is None:
            # should_wait distinguishes "event still unfolding, keep buffering as-is" (paper
            # §3.2.1) from other reasons the extractor returned no episode (filtered message,
            # retry path); both currently buffer identically, but the signal is now preserved
            # for extraction-stats fidelity rather than being discarded at this call site.
            if not should_wait:
                # Deliberately using console.print (not logger) here: this line is asserted on
                # via capsys in tests/test_stage1_should_wait.py, which requires stdout captured
                # by pytest at call time. StructuredLogger's StreamHandler binds sys.stdout at
                # handler-construction time, which predates pytest's capsys redirection and would
                # break that assertion.
                console.print(
                    f"  [yellow][!] Conv-{conv_id} msg {idx}: episode_result is None with "
                    f"should_wait=False (non-boundary reason, not 'still unfolding')[/yellow]"
                )
            history_raw_data_list.append(raw_data)
        elif isinstance(episode_result, Episode):
            if smart_mask_flag:
                history_raw_data_list = [history_raw_data_list[-1], raw_data]
            else:
                history_raw_data_list = [raw_data]
            # summary is already set by _generate_episode_memory as content[:200]+"..."
            episode_list.append(episode_result)
        else:
            logger.error(f"  [ERROR] Unexpected result type: {episode_result}")
            raise RuntimeError("Episode extraction returned unexpected result")

    # Update progress to 100%
    if progress and task_id is not None:
        progress.update(task_id, completed=total_messages)

    # Handle remaining messages as the final episode
    if history_raw_data_list:
        episode = Episode(
            type=RawDataType.CONVERSATION,
            event_id=str(uuid.uuid4()),
            user_id_list=list(speakers),
            original_data=history_raw_data_list,
            timestamp=(episode_list[-1].timestamp) if episode_list else datetime.now(),
            summary="(pending)",
        )

        # Generate episode memory for the final segment
        try:
            processed_data = [episode_extractor._data_process(rd) for rd in history_raw_data_list]
            processed_data = [d for d in processed_data if d is not None]
            episode = await episode_extractor._generate_episode_memory(episode, processed_data)
            episode.original_data = processed_data
        except Exception as e:
            logger.warn(
                f"  [!] Final segment episode memory generation failed: {e}"
            )
            episode.original_data = [
                episode_extractor._data_process(rd) for rd in history_raw_data_list
            ]
            episode.original_data = [d for d in episode.original_data if d is not None]

        episode_list.append(episode)

    return episode_list


# ==================== Single Conversation Processing ====================


async def process_single_conversation(
    conv_id: str,
    conversation: list,
    save_dir: Path,
    llm_provider: LLMProvider = None,
    progress_counter: dict = None,
    progress: Progress = None,
    task_id: int = None,
) -> tuple:
    """Process a single conversation and return results."""
    try:
        if progress and task_id is not None:
            progress.update(task_id, status="Processing")

        raw_data_list = convert_conversation_to_raw_data_list(conversation)
        episode_extractor = ConvEpisodeExtractor(llm_provider=llm_provider)
        episode_list = await episode_extraction_from_conversation(
            raw_data_list,
            llm_provider=llm_provider,
            episode_extractor=episode_extractor,
            conv_id=conv_id,
            progress=progress,
            task_id=task_id,
        )

        # Normalize timestamps before saving
        for ep in episode_list:
            if hasattr(ep, "timestamp"):
                ts = ep.timestamp
                if isinstance(ts, (int, float)):
                    ep.timestamp = datetime.fromtimestamp(ts)
                elif isinstance(ts, str):
                    ep.timestamp = from_iso_format(ts)
                elif not isinstance(ts, datetime):
                    ep.timestamp = get_now_with_timezone()

        # Save
        episode_dicts = [ep.to_dict() for ep in episode_list]
        output_file = save_dir / f"episode_list_conv_{conv_id}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(episode_dicts, f, ensure_ascii=False, indent=2)

        if progress_counter:
            progress_counter["completed"] += 1

        return conv_id, episode_list

    except Exception as e:
        logger.error(f"\n[ERROR] Conversation {conv_id} failed: {e}")
        if progress_counter:
            progress_counter["completed"] += 1
            progress_counter["failed"] += 1
        import traceback

        traceback.print_exc()
        return conv_id, []


# ==================== Main ====================


async def main():
    config = ExperimentConfig()
    llm_service = config.llm_service
    dataset_path = config.dataset_path
    raw_data_dict = load_locomo_raw_data(dataset_path)

    save_dir = config.episodes_dir()
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.info("\n" + "=" * 80 + "")
    logger.info("Stage 1: Memory Extraction (Episode Boundary Detection)")
    logger.info("" + "=" * 80 + "\n")

    logger.info(f"[INFO] Total conversations: {len(raw_data_dict)}", style="bold cyan")
    total_messages = sum(len(conv) for conv in raw_data_dict.values())
    logger.info(f"[INFO] Total messages: {total_messages}", style="bold blue")
    logger.info(f"[INFO] Save directory: {save_dir}", style="bold green")

    # Initialize shared LLM Provider
    logger.info("[INFO] Initializing LLM Provider...", style="yellow")
    logger.info(f"   Model: {config.llm_config[llm_service]['model']}", style="dim")
    logger.info(f"   Base URL: {config.llm_config[llm_service]['base_url']}", style="dim")

    shared_llm_provider = LLMProvider(
        provider_type="openai",
        model=config.llm_config[llm_service]["model"],
        api_key=config.llm_config[llm_service]["api_key"],
        base_url=config.llm_config[llm_service]["base_url"],
        temperature=config.llm_config[llm_service]["temperature"],
        max_tokens=config.llm_config[llm_service]["max_tokens"],
    )

    progress_counter = {"total": len(raw_data_dict), "completed": 0, "failed": 0}

    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("*"),
        TaskProgressColumn(),
        TextColumn("*"),
        TimeElapsedColumn(),
        TextColumn("*"),
        TimeRemainingColumn(),
        TextColumn("*"),
        TextColumn("[bold blue]{task.fields[status]}"),
        console=console,
        transient=False,
        refresh_per_second=1,
    ) as progress:
        main_task = progress.add_task(
            "[bold cyan][MAIN] Total Progress",
            total=len(raw_data_dict),
            completed=0,
            status="Processing",
        )

        conversation_tasks = {}
        updated_tasks = []

        for conv_id, conversation in raw_data_dict.items():
            conv_task_id = progress.add_task(
                f"[yellow]Conv-{conv_id}",
                total=len(conversation),
                completed=0,
                status="Waiting",
            )
            conversation_tasks[conv_id] = conv_task_id

            task = process_single_conversation(
                conv_id,
                conversation,
                save_dir,
                llm_provider=shared_llm_provider,
                progress_counter=progress_counter,
                progress=progress,
                task_id=conv_task_id,
            )
            updated_tasks.append(task)

        async def run_with_completion(task, conv_id):
            result = await task
            progress.update(
                conversation_tasks[conv_id],
                status="[green]Done[/green]",
                completed=progress.tasks[conversation_tasks[conv_id]].total,
            )
            progress.update(main_task, advance=1)
            return result

        results = await asyncio.gather(
            *[
                run_with_completion(task, conv_id)
                for (conv_id, _), task in zip(raw_data_dict.items(), updated_tasks)
            ]
        )

        progress.update(main_task, status="[green]Completed[/green]")

    elapsed = time.time() - start_time

    # Summary
    all_episodes = []
    successful = 0
    for conv_id, ep_list in results:
        if ep_list:
            successful += 1
            all_episodes.extend(ep_list)

    logger.info("\n" + "=" * 60, style="dim")
    logger.info("[STATS] Processing Statistics:", style="bold")
    logger.info(f"   [SUCCESS] Conversations: {successful}/{len(raw_data_dict)}", style="green")
    logger.info(f"   [INFO] Total episodes: {len(all_episodes)}", style="blue")
    logger.info(f"   [TIME] Elapsed: {elapsed:.2f}s", style="yellow")
    logger.info(
        f"   [TIME] Average per conversation: {elapsed / len(raw_data_dict):.2f}s", style="cyan"
    )
    logger.info("=" * 60, style="dim")

    # Save summary
    all_dicts = [ep.to_dict() for ep in all_episodes]
    summary_file = save_dir / "episode_list_all.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_dicts, f, ensure_ascii=False, indent=2)
    logger.info(f"\n[SAVE] Summary saved to: {summary_file}", style="green")

    # Save processing summary
    summary = {
        "total_conversations": len(raw_data_dict),
        "successful_conversations": successful,
        "total_episodes": len(all_episodes),
        "processing_time_seconds": elapsed,
        "average_time_per_conversation": elapsed / len(raw_data_dict),
        "conversation_results": {conv_id: len(ep_list) for conv_id, ep_list in results},
    }
    summary_info_file = save_dir / "processing_summary.json"
    with open(summary_info_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"[SAVE] Processing summary saved to: {summary_info_file}\n", style="green")


if __name__ == "__main__":
    asyncio.run(main())
