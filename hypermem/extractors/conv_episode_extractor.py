"""Conversation episode extractor — stage 1 of the HyperMem write path.

This module segments a chat transcript into episodes. It is called once per incoming message
with all prior messages as history; most calls return no episode because the event is still
unfolding. When the LLM detects a topic shift or a significant time gap, the accumulated
history is closed into one `Episode` and summarised.

A call takes a `ConvEpisodeExtractRequest` with `history_raw_data_list` (prior messages),
`new_raw_data_list` (usually a single new message), `user_id_list`, and `smart_mask_flag`.
Message payloads are dicts carrying `speaker_id`, `speaker_name`, `content`, `timestamp`, and
an optional `msgType`. It returns `(Episode | None, StatusResult | None)`; a returned `Episode`
has `subject`, `summary`, `episode_description`, `participants` and `timestamp` populated, and
retains the source messages in `original_data`.

Boundary decisions come from `hypermem.prompts.conv_prompts.CONV_BOUNDARY_DETECTION_PROMPT` and
summarisation from `hypermem.prompts.episode_prompts.EPISODE_GENERATION_PROMPT`, costing two LLM
calls per emitted episode and one per non-boundary message. `json_repair` recovers malformed
responses when it is installed.

Keeping those two phases as separate calls is deliberate: detection runs on every message and
must be cheap, while generation runs only at boundaries and is retried up to three times. If
all generation retries fail the episode is still returned, carrying only the boundary
detector's `topic_summary` — degraded, not lost.

Example:
    Driving the extractor over a message stream::

        extractor = ConvEpisodeExtractor(llm_provider=provider)
        episodes, history = [], []
        for message in raw_messages:
            episode, status = await extractor.extract_episode(
                ConvEpisodeExtractRequest(
                    history_raw_data_list=history,
                    new_raw_data_list=[message],
                    user_id_list=["u1", "u2"],
                )
            )
            if episode is None:
                history.append(message)   # status.should_wait is normally True here
            else:
                episodes.append(episode)
                history = [message]       # reset the buffer past the boundary

    See `hypermem/main/stage1_memory_extraction.py` for the production driver, which adds
    retries, smart masking and progress reporting.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

try:
    import json_repair
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False

from hypermem.extractors.episode_extractor import (
    EpisodeExtractor,
    EpisodeExtractRequest,
    RawData,
    StatusResult,
)
from hypermem.llm.llm_provider import LLMProvider
from hypermem.prompts.conv_prompts import CONV_BOUNDARY_DETECTION_PROMPT
from hypermem.prompts.episode_prompts import (
    DEFAULT_CUSTOM_INSTRUCTIONS,
    EPISODE_GENERATION_PROMPT,
)
from hypermem.types import Episode, RawDataType
from hypermem.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BoundaryDetectionResult:
    """Result of episode boundary detection in conversation.

    Indicates whether the conversation should end an episode, wait for more data,
    and provides reasoning and confidence scores for the decision.

    Attributes:
        should_end: True if an episode boundary was detected, False otherwise.
        should_wait: True if more data is needed before decision, False otherwise.
        reasoning: Explanation for the boundary decision.
        confidence: Confidence score (0.0-1.0) of the boundary detection.
        topic_summary: Optional summary of the episode topic (if boundary detected).
    """
    should_end: bool
    should_wait: bool
    reasoning: str
    confidence: float
    topic_summary: str | None = None


@dataclass
class ConvEpisodeExtractRequest(EpisodeExtractRequest):
    """Request to extract episodes from conversation data.

    Extends EpisodeExtractRequest with conversation-specific semantics.
    All fields inherited from EpisodeExtractRequest.
    """
    pass


class ConvEpisodeExtractor(EpisodeExtractor):
    """Segments conversation transcripts into episodes. Sole concrete `EpisodeExtractor`.

    As stage 1, it produces the `Episode` objects that `TopicExtractor` groups into topics and
    that `HypergraphExtractor` later materialises as L2 nodes. It is the only component that
    reads raw message dicts; everything downstream works on typed episodes.

    A message becomes an episode in four steps. `_data_process` filters unsupported message
    types and substitutes placeholders for non-text payloads (`[Image]`, `[Video]`, `[Audio]`,
    `[File]`). `_detect_boundary` then renders history and new messages as timestamped text,
    computes a human-readable time gap, and asks the LLM for `should_end` / `should_wait`. On
    `should_end`, an `Episode` is built with a UUID, participants scraped from `speaker_id` and
    `referList`, and the boundary detector's topic summary. Finally `_generate_episode_memory`
    enriches it with `subject`, `summary` and `episode_description`, retried up to three times
    before giving up.

    When `request.smart_mask_flag` is set, boundary detection sees `history[:-1]` rather than
    the full history, and the caller retains the last history message when resetting its
    buffer. This keeps one message of overlap across the boundary so an episode that was
    misjudged by a single turn can still be recovered by the next window. The flag is set by
    the caller (see `stage1_memory_extraction.py`), not decided here.

    Cost is one boundary-detection call per message plus one generation call per emitted
    episode, which dominates stage-1 runtime. `_detect_boundary` short-circuits without an LLM
    call when there is no history.

    Attributes:
        llm_provider: Provider used for both boundary detection and memory generation.
        raw_data_type: Always `RawDataType.CONVERSATION`.
        llm_kwargs: Extra keyword arguments forwarded to the provider.
    """

    def __init__(
        self,
        llm_provider: LLMProvider = LLMProvider,  # type: ignore[assignment]
        **llm_kwargs: Any,
    ) -> None:
        """Initialize conversation episode extractor.

        Args:
            llm_provider: LLM provider instance for extraction (defaults to LLMProvider class).
            **llm_kwargs: Additional keyword arguments for the LLM provider.
        """
        super().__init__(RawDataType.CONVERSATION, llm_provider, **llm_kwargs)
        self.llm_provider = llm_provider

    # ==================== Participant Extraction ====================

    def _extract_participant_ids(self, chat_raw_data_list: list[dict[str, Any]]) -> list[str]:
        """Extract all participant IDs from chat data.

        Scans message dicts for 'speaker_id' and 'referList' fields to collect
        all unique participants in the conversation.

        Args:
            chat_raw_data_list: List of message dicts with speaker and refer info.

        Returns:
            List of unique participant IDs found in the data.
        """
        participant_ids = set()

        for raw_data in chat_raw_data_list:
            if 'speaker_id' in raw_data and raw_data['speaker_id']:
                participant_ids.add(raw_data['speaker_id'])

            if 'referList' in raw_data and raw_data['referList']:
                for refer_item in raw_data['referList']:
                    if isinstance(refer_item, dict):
                        if '_id' in refer_item:
                            participant_ids.add(str(refer_item['_id']))
                        elif 'id' in refer_item:
                            participant_ids.add(refer_item['id'])
                    elif isinstance(refer_item, str):
                        participant_ids.add(refer_item)

        return list(participant_ids)

    # ==================== Conversation Formatting ====================

    def _format_conversation_dicts(
        self, messages: list[dict[str, Any]], include_timestamps: bool = False
    ) -> str:
        """Format conversation from message dictionaries into plain text.

        Converts a list of message dicts to a readable text format with
        optional timestamps. Skips messages without content.

        Args:
            messages: List of message dicts with 'speaker_name', 'content', 'timestamp' keys.
            include_timestamps: If True, prepend ISO timestamps to each message.

        Returns:
            Newline-separated conversation text.
        """
        lines = []
        for i, msg in enumerate(messages):
            content = msg.get("content", "")
            speaker_name = msg.get("speaker_name", "")
            timestamp = msg.get("timestamp", "")

            if content:
                if include_timestamps and timestamp:
                    try:
                        if isinstance(timestamp, datetime):
                            time_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
                        elif isinstance(timestamp, str):
                            dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                            time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                        else:
                            lines.append(f"{speaker_name}: {content}")
                            continue
                        lines.append(f"[{time_str}] {speaker_name}: {content}")
                    except (ValueError, AttributeError, TypeError):
                        lines.append(f"{speaker_name}: {content}")
                else:
                    lines.append(f"{speaker_name}: {content}")
            else:
                logger.warning(f"Message {i} has no content: {msg}")
        return "\n".join(lines)

    def _format_conversation_json_text(self, data_list: list[dict[str, Any]]) -> str:
        """
        Format conversation messages as JSON text for episode generation prompt.
        Matches the old project's get_conversation_json_text format.
        """
        lines = []
        for data in data_list:
            speaker = data.get('speaker_name') or data.get('sender', 'Unknown')
            content = data.get('content', '')
            timestamp = data.get('timestamp', '')

            if timestamp:
                lines.append(
                    f"""
                {{
                    "timestamp": {timestamp},
                    "speaker": {speaker},
                    "content": {content}
                }}""")
            else:
                lines.append(
                    f"""
                {{
                    "speaker": {speaker},
                    "content": {content}
                }}""")
        return "\n".join(lines)

    # ==================== Timestamp Utilities ====================

    def _parse_timestamp(self, timestamp: Any) -> datetime:
        """Parse various timestamp formats to datetime."""
        if isinstance(timestamp, datetime):
            return timestamp
        elif isinstance(timestamp, (int, float)):
            return datetime.fromtimestamp(timestamp)
        elif isinstance(timestamp, str):
            try:
                if timestamp.isdigit():
                    return datetime.fromtimestamp(int(timestamp))
                else:
                    return datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            except (ValueError, AttributeError):
                logger.error(f"Failed to parse timestamp: {timestamp}")
                return datetime.now()
        else:
            logger.error(f"Unknown timestamp format: {timestamp}")
            return datetime.now()

    def _format_timestamp(self, dt: datetime) -> str:
        """Format datetime to human-readable string."""
        weekday = dt.strftime("%A")
        month_day = dt.strftime("%B %d, %Y")
        time_of_day = dt.strftime("%I:%M %p")
        return f"{month_day} ({weekday}) at {time_of_day} UTC"

    # ==================== Time Gap Calculation ====================

    def _calculate_time_gap(
        self, conversation_history: list[dict[str, Any]], new_messages: list[dict[str, Any]]
    ) -> str:
        if not conversation_history or not new_messages:
            return "No time gap information available"

        try:
            last_history_msg = conversation_history[-1]
            first_new_msg = new_messages[0]

            last_timestamp_str = last_history_msg.get("timestamp", "")
            first_timestamp_str = first_new_msg.get("timestamp", "")

            if not last_timestamp_str or not first_timestamp_str:
                return "No timestamp information available"

            try:
                if isinstance(last_timestamp_str, datetime):
                    last_time = last_timestamp_str
                elif isinstance(last_timestamp_str, str):
                    last_time = datetime.fromisoformat(last_timestamp_str.replace("Z", "+00:00"))
                else:
                    return "Invalid timestamp format for last message"

                if isinstance(first_timestamp_str, datetime):
                    first_time = first_timestamp_str
                elif isinstance(first_timestamp_str, str):
                    first_time = datetime.fromisoformat(first_timestamp_str.replace("Z", "+00:00"))
                else:
                    return "Invalid timestamp format for first message"
            except (ValueError, TypeError):
                return "Failed to parse timestamps"

            time_diff = first_time - last_time
            total_seconds = time_diff.total_seconds()

            if total_seconds < 0:
                return "Time gap: Messages appear to be out of order"
            elif total_seconds < 60:
                return f"Time gap: {int(total_seconds)} seconds (immediate response)"
            elif total_seconds < 3600:
                minutes = int(total_seconds // 60)
                return f"Time gap: {minutes} minutes (recent conversation)"
            elif total_seconds < 86400:
                hours = int(total_seconds // 3600)
                return f"Time gap: {hours} hours (same day, but significant pause)"
            else:
                days = int(total_seconds // 86400)
                return f"Time gap: {days} days (long gap, likely new conversation)"

        except (ValueError, KeyError, AttributeError) as e:
            return f"Time gap calculation error: {str(e)}"

    # ==================== Boundary Detection ====================

    async def _detect_boundary(
        self, conversation_history: list[dict[str, Any]], new_messages: list[dict[str, Any]]
    ) -> BoundaryDetectionResult:
        if not conversation_history:
            return BoundaryDetectionResult(
                should_end=False,
                should_wait=False,
                reasoning="First messages in conversation",
                confidence=1.0,
                topic_summary=""
            )
        history_text = self._format_conversation_dicts(conversation_history, include_timestamps=True)
        new_text = self._format_conversation_dicts(new_messages, include_timestamps=True)
        time_gap_info = self._calculate_time_gap(conversation_history, new_messages)

        logger.debug(
            f"Detect boundary – history chars: {len(history_text)} new chars: {len(new_text)} time gap: {time_gap_info}"
        )

        prompt = CONV_BOUNDARY_DETECTION_PROMPT.format(
            conversation_history=history_text, new_messages=new_text, time_gap_info=time_gap_info
        )

        resp = await self.llm_provider.generate(prompt, response_format={"type": "json_object"})
        logger.debug(f"Boundary response length: {len(resp)} chars")

        try:
            data = json.loads(resp)
        except json.JSONDecodeError:
            if HAS_JSON_REPAIR:
                data = json_repair.loads(resp)
            else:
                return BoundaryDetectionResult(
                    should_end=False,
                    should_wait=True,
                    reasoning="Failed to parse LLM response",
                    confidence=1.0,
                    topic_summary="",
                )

        return BoundaryDetectionResult(
            should_end=data.get("should_end", False),
            should_wait=data.get("should_wait", True),
            reasoning=data.get("reasoning", "No reason provided"),
            confidence=data.get("confidence", 1.0),
            topic_summary=data.get("topic_summary", ""),
        )

    # ==================== Episode Memory Generation ====================

    async def _generate_episode_memory(self, episode: Episode, message_dict_list: list[dict[str, Any]]) -> Episode:
        """
        Generate episodic memory (subject + episode_description) for an Episode.
        Uses EPISODE_GENERATION_PROMPT to call LLM, then updates the episode in place.
        Returns the updated episode.

        This matches the old project's EpisodeMemoryExtractor.extract_memory(use_group_prompt=True).
        """
        # Format conversation as JSON text (same as old project's get_conversation_json_text)
        conversation_text = self._format_conversation_json_text(message_dict_list)

        # Parse and format start time
        start_time = self._parse_timestamp(episode.timestamp)
        start_time_str = self._format_timestamp(start_time)

        prompt = EPISODE_GENERATION_PROMPT.format(
            conversation_start_time=start_time_str,
            conversation=conversation_text,
            custom_instructions=DEFAULT_CUSTOM_INSTRUCTIONS,
        )

        response = await self.llm_provider.generate(prompt, response_format={"type": "json_object"})

        # JSON mode should guarantee valid JSON; use json_repair as fallback
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            if HAS_JSON_REPAIR:
                data = json_repair.loads(response)
            else:
                raise

        if "title" not in data:
            data["title"] = "Conversation Episode"
        if "content" not in data:
            data["content"] = conversation_text
        if "summary" not in data:
            data["summary"] = data["content"][:200] + "..."

        # Update episode fields: subject (title) - summary (brief) - episode_description (detailed)
        episode.subject = data["title"]
        episode.summary = data["summary"]
        episode.episode_description = data["content"]

        return episode

    # ==================== Main Extraction ====================

    async def extract_episode(
        self, request: EpisodeExtractRequest
    ) -> tuple[Episode | None, StatusResult | None]:
        """Decide whether the buffered conversation has closed, and emit an episode if so.

        WHAT IT EXTRACTS
            A semantically cohesive stretch of dialogue, with participants, start timestamp,
            an LLM-written title (`subject`), a short `summary`, and a detailed
            `episode_description`. Source messages are preserved in `original_data`.

        HOW IT FEEDS THE NEXT STAGE
            The emitted episode is appended to the caller's episode list and later passed to
            `TopicExtractor.extract_topic`. Topic matching reads `subject`, `summary`,
            `keywords` and `episode_description`, so generation failures here degrade topic
            quality downstream even though the episode itself survives.

        Args:
            request: History and new raw messages, participant IDs, and `smart_mask_flag`.

        Returns:
            `(Episode, StatusResult)` at a boundary. `(None, StatusResult(should_wait=True))`
            when the event is still unfolding, when every new message was filtered out as an
            unsupported type, or when the LLM response could not be parsed and `json_repair`
            is unavailable.

        Note:
            Never raises on LLM failure. Memory-generation errors are retried three times and
            then swallowed, returning an episode that carries only the boundary detector's
            topic summary. Callers wanting strict behaviour must check `episode.subject`.
        """
        history_message_dict_list = []
        for raw_data in request.history_raw_data_list:
            processed_data = self._data_process(raw_data)
            if processed_data is not None:
                history_message_dict_list.append(processed_data)

        if request.new_raw_data_list and self._data_process(request.new_raw_data_list[-1]) is None:
            logger.warning("Last new_raw_data is None, skipping")
            return (None, StatusResult(should_wait=True))

        new_message_dict_list = []
        for new_raw_data in request.new_raw_data_list:
            processed_data = self._data_process(new_raw_data)
            if processed_data is not None:
                new_message_dict_list.append(processed_data)

        if not new_message_dict_list:
            logger.warning("No valid new messages to process (all filtered)")
            return (None, StatusResult(should_wait=True))

        if request.smart_mask_flag:
            boundary_detection_result = await self._detect_boundary(
                conversation_history=history_message_dict_list[:-1],
                new_messages=new_message_dict_list,
            )
        else:
            boundary_detection_result = await self._detect_boundary(
                conversation_history=history_message_dict_list,
                new_messages=new_message_dict_list,
            )
        should_end = boundary_detection_result.should_end
        should_wait = boundary_detection_result.should_wait
        reason = boundary_detection_result.reasoning

        status_control_result = StatusResult(should_wait=should_wait)

        if should_end:
            # Episode.timestamp requires a datetime; normalize whatever shape the raw
            # data carried (str/int/float/datetime) via the existing parser helper.
            episode_timestamp = self._parse_timestamp(
                history_message_dict_list[-1].get("timestamp")
            )

            participants = self._extract_participant_ids(history_message_dict_list)
            episode = Episode(
                event_id=str(uuid.uuid4()),
                user_id_list=request.user_id_list,
                original_data=history_message_dict_list,
                timestamp=episode_timestamp,
                summary=boundary_detection_result.topic_summary or "",
                participants=participants,
                type=self.raw_data_type,
            )

            # Generate episodic memory (subject + episode_description)
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    logger.debug(f"Triggering episode memory generation (attempt {attempt + 1}/{max_retries})")
                    now = time.time()
                    episode = await self._generate_episode_memory(episode, history_message_dict_list)
                    logger.debug(f"Episode memory generation completed in {time.time() - now:.2f}s")
                    logger.info("Episode memory generated successfully")
                    return (episode, status_control_result)
                except Exception as e:
                    logger.error(f"Episode memory generation failed: {e} (attempt {attempt + 1}/{max_retries})")

                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5)
                else:
                    logger.error("All retries failed for episode memory generation")

            return (episode, status_control_result)
        elif should_wait:
            logger.debug(f"Waiting for more messages: {reason}")
        return (None, status_control_result)

    # ==================== Data Processing ====================

    def _data_process(self, raw_data: RawData) -> dict[str, Any] | None:
        """Process raw data, including message type filtering and preprocessing."""
        content = raw_data.content.copy() if isinstance(raw_data.content, dict) else raw_data.content

        msg_type = content.get('msgType') if isinstance(content, dict) else None

        SUPPORTED_MSG_TYPES = {
            1: None,           # TEXT
            2: "[Image]",
            3: "[Video]",
            4: "[Audio]",
            5: "[File]",
            6: "[File]",
        }

        if isinstance(content, dict) and msg_type is not None:
            if msg_type not in SUPPORTED_MSG_TYPES:
                logger.warning(f"Skipping unsupported message type: {msg_type}")
                return None

            placeholder = SUPPORTED_MSG_TYPES[msg_type]
            if placeholder is not None:
                content = content.copy()
                content['content'] = placeholder
                logger.debug(f"Message type {msg_type} replaced with placeholder: {placeholder}")

        return content
