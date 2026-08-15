"""Episode extraction interface — the modality seam of the HyperMem write path.

Every stage-1 extractor implements the same contract: consume a stream of raw content and emit
`Episode` objects at detected boundaries. Episode boundaries are the only genuinely
modality-specific step in the pipeline — a chat log, an email thread and a document each
segment differently, while topics and facts operate on `Episode` objects and are
modality-agnostic. This module is where that variation is isolated.

A call takes an `EpisodeExtractRequest`, carrying prior `RawData` (history), new `RawData`, and
participant IDs. Each `RawData` is one unit of source content — a chat message, an email —
plus its metadata, and round-trips through JSON so checkpoints can be replayed. The call
returns `tuple[Episode | None, StatusResult | None]`: an `Episode` appears only at a detected
boundary, and otherwise `StatusResult.should_wait` tells the caller whether the event is still
unfolding (keep buffering) or extraction declined for another reason.

Only `hypermem.types` (for `Episode` and `RawDataType`) and `hypermem.llm.llm_provider` (for the
provider handle subclasses hold) are needed here; the module issues no LLM calls of its own.
`ConvEpisodeExtractor` (conv_episode_extractor.py) is currently the only concrete subclass,
covering `RawDataType.CONVERSATION`.

Example:
    Implementing a new modality requires only `extract_episode`::

        class EmailEpisodeExtractor(EpisodeExtractor):
            def __init__(self, llm_provider):
                super().__init__(RawDataType.EMAIL, llm_provider)

            async def extract_episode(self, request):
                if not self._thread_is_closed(request.new_raw_data_list):
                    return None, StatusResult(should_wait=True)
                return self._build_episode(request), StatusResult(should_wait=False)

See `hypermem/extractors/README.md` for how stage 1 feeds `TopicExtractor`.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from hypermem.llm.llm_provider import LLMProvider
from hypermem.types import Episode, RawDataType

iso_pattern = r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}'


@dataclass
class RawData:
    """Raw data structure for storing original content.

    Wraps original conversation transcripts, emails, or other content
    with associated metadata and serialization support for JSON interchange.

    Attributes:
        content: The primary content payload (dict, typically with "messages" key).
        data_id: Unique identifier for this raw data segment (e.g., "conv_123").
        data_type: Optional content type (e.g., "conversation", "email").
        metadata: Optional metadata dict with creation time, participants, etc.
    """
    content: dict[str, Any]
    data_id: str
    data_type: str | None = None
    metadata: dict[str, Any] | None = None

    def _serialize_value(self, value: Any) -> Any:
        """Convert a value to JSON-serializable format.

        Recursively serializes datetime objects to ISO format strings and
        handles nested dicts, lists, and objects with __dict__.

        Args:
            value: Any Python object (datetime, dict, list, object, etc.).

        Returns:
            JSON-serializable equivalent of the value.
        """
        if isinstance(value, datetime):
            return value.isoformat()
        elif isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        elif isinstance(value, (list, tuple)):
            return [self._serialize_value(item) for item in value]
        elif hasattr(value, '__dict__'):
            return self._serialize_value(value.__dict__)
        else:
            return value

    def _deserialize_value(self, value: Any, field_name: str = "") -> Any:
        """Convert a JSON value back to Python types, reconstructing datetimes.

        Detects datetime fields by name heuristic and parses ISO format strings
        back to datetime objects. Recursively processes dicts and lists.

        Args:
            value: JSON-serializable value (str, dict, list, etc.).
            field_name: Name of the field being deserialized (for heuristic matching).

        Returns:
            Python value with datetimes reconstructed where applicable.
        """
        if isinstance(value, str):
            if self._is_datetime_field(field_name) and self._is_iso_datetime(value):
                try:
                    from hypermem.utils.datetime_utils import from_iso_format
                    return from_iso_format(value)
                except (ValueError, ImportError):
                    return value
            return value
        elif isinstance(value, dict):
            return {k: self._deserialize_value(v, k) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._deserialize_value(item, field_name) for item in value]
        else:
            return value

    def _is_datetime_field(self, field_name: str) -> bool:
        """Check if a field name indicates it should contain a datetime value.

        Uses heuristics: exact name match, suffix match (_time, _timestamp, _at, _date),
        and known exclusions to avoid false positives.

        Args:
            field_name: Name of the field to check.

        Returns:
            True if the field name suggests a datetime value, False otherwise.
        """
        if not isinstance(field_name, str):
            return False

        exact_datetime_fields = {
            'timestamp', 'createTime', 'updateTime', 'create_time', 'update_time',
            'sent_timestamp', 'received_timestamp', 'create_timestamp', 'last_update_timestamp',
            'modify_timestamp', 'readUpdateTime', 'created_at', 'updated_at',
            'joinTime', 'leaveTime', 'lastOnlineTime', 'sync_time', 'processed_at',
            'start_time', 'end_time', 'event_time', 'build_timestamp', 'datetime',
            'created', 'updated'
        }

        field_lower = field_name.lower()

        if field_name in exact_datetime_fields or field_lower in exact_datetime_fields:
            return True

        exclusions = {
            'runtime', 'timeout', 'timeline', 'timestamp_format', 'time_zone',
            'time_limit', 'timestamp_count', 'timestamp_enabled', 'time_sync',
            'playtime', 'lifetime', 'uptime', 'downtime'
        }

        if field_name in exclusions or field_lower in exclusions:
            return False

        time_suffixes = ['_time', '_timestamp', '_at', '_date']
        for suffix in time_suffixes:
            if field_name.endswith(suffix) or field_lower.endswith(suffix):
                return True

        if field_name.endswith('Time') and not field_name.endswith('runtime'):
            return True

        if field_name.endswith('Timestamp'):
            return True

        return False

    def _is_iso_datetime(self, value: str) -> bool:
        """Check if a string matches ISO 8601 datetime format (YYYY-MM-DDTHH:MM:SS).

        Args:
            value: String to validate.

        Returns:
            True if value matches ISO datetime pattern, False otherwise.
        """
        if not isinstance(value, str) or len(value) < 19:
            return False
        return bool(re.match(iso_pattern, value))

    def to_json(self) -> str:
        """Serialize RawData instance to a JSON string.

        Converts all datetime values to ISO format and preserves nested structures.

        Returns:
            JSON string representation of this RawData instance.

        Raises:
            ValueError: If the content or metadata cannot be serialized to JSON.
        """
        try:
            data = {
                'content': self._serialize_value(self.content),
                'data_id': self.data_id,
                'data_type': self.data_type,
                'metadata': self._serialize_value(self.metadata) if self.metadata else None
            }
            return json.dumps(data, ensure_ascii=False, separators=(',', ':'))
        except (TypeError, ValueError) as e:
            raise ValueError(f"Cannot serialize RawData to JSON: {e}") from e

    @classmethod
    def from_json_str(cls, json_str: str) -> RawData:
        """Deserialize a RawData instance from a JSON string.

        Reconstructs datetime fields by name heuristic. Validates that the JSON
        contains required fields 'content' and 'data_id'.

        Args:
            json_str: JSON string produced by to_json().

        Returns:
            New RawData instance with deserialized content.

        Raises:
            ValueError: If the JSON is invalid, malformed, or missing required fields.
        """
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}") from e

        if not isinstance(data, dict):
            raise ValueError("JSON must be an object")

        if 'content' not in data or 'data_id' not in data:
            raise ValueError("JSON missing required fields: content and data_id")

        instance = cls.__new__(cls)
        instance.content = instance._deserialize_value(data['content'], 'content')
        instance.data_id = data['data_id']
        instance.data_type = data.get('data_type')
        instance.metadata = instance._deserialize_value(data.get('metadata'), 'metadata') if data.get('metadata') else None

        return instance


@dataclass
class EpisodeExtractRequest:
    """Request to extract episodes from raw data.

    Bundles history data (prior conversations), new data (recent additions),
    and user context for episode boundary detection and extraction.

    Attributes:
        history_raw_data_list: Prior conversation data to maintain continuity.
        new_raw_data_list: New conversation data to process for episode boundaries.
        user_id_list: List of user IDs involved in the conversation.
        smart_mask_flag: Optional flag to enable smart masking in extraction.
    """
    history_raw_data_list: list[RawData]
    new_raw_data_list: list[RawData]
    user_id_list: list[str]
    smart_mask_flag: bool | None = False


@dataclass
class StatusResult:
    """Status control result from episode extraction.

    Indicates whether the extraction process should wait for more data
    before proceeding to the next stage.

    Attributes:
        should_wait: True if extraction should defer pending more data, False otherwise.
    """
    should_wait: bool


class EpisodeExtractor(ABC):
    """Abstract base for stage-1 extractors that segment raw content into episodes.

    This is the first stage of the HyperMem write path, converting an unbounded stream of raw
    content into the bounded `Episode` units that `TopicExtractor` consumes. Nothing downstream
    of this class sees `RawData`; the episode is the pipeline's universal currency.

    Because it consumes a stream rather than a finished collection, this is the only extractor
    that can decline to produce output. Callers invoke `extract_episode` once per new item and
    interpret the result as follows:

    ==========================  ========================================================
    Result                      Caller action
    ==========================  ========================================================
    `(None, should_wait=True)`  Event still unfolding. Append the item to history.
    `(None, should_wait=False)` No episode for another reason (filtered or malformed
                                item). Still buffer, but the distinction is preserved
                                for extraction statistics.
    `(Episode, ...)`            Boundary reached. Emit and reset the history buffer.
    ==========================  ========================================================

    Subclasses must not retain conversation state between calls. History arrives on every
    request, which is what makes stage 1 checkpointable and resumable mid-conversation.

    Attributes:
        raw_data_type: Modality this extractor handles, e.g. `RawDataType.CONVERSATION`.
        llm_kwargs: Extra keyword arguments forwarded to the LLM provider.
        _llm_provider: Provider handle used by subclasses for boundary detection.
    """

    def __init__(
        self,
        raw_data_type: RawDataType,
        # Defaults to the LLMProvider *class* as a sentinel; every concrete caller
        # passes a real instance (see ConvEpisodeExtractor call sites), so this
        # default is never actually invoked as a provider at runtime.
        llm_provider: LLMProvider = LLMProvider,  # type: ignore[assignment]
        **llm_kwargs: Any,
    ) -> None:
        """Initialize the episode extractor.

        Args:
            raw_data_type: Type of raw data to process (e.g., RawDataType.CONVERSATION).
            llm_provider: LLM provider instance for extraction (defaults to LLMProvider class).
            **llm_kwargs: Additional keyword arguments for the LLM provider.
        """
        self.raw_data_type = raw_data_type
        self.llm_kwargs = llm_kwargs
        self._llm_provider = llm_provider

    @abstractmethod
    async def extract_episode(self, request: EpisodeExtractRequest) -> tuple[Episode | None, StatusResult | None]:
        """Detect an episode boundary in the new raw data and emit an episode if one closed.

        WHAT IT EXTRACTS
            A semantically cohesive segment of the stream, summarised and attributed. The
            returned `Episode` carries `original_data` for traceability plus LLM-generated
            `subject`, `summary` and `episode_description` fields.

        HOW IT FEEDS THE NEXT STAGE
            Emitted episodes accumulate in the caller's list and are passed one at a time to
            `TopicExtractor.extract_topic`, which matches each against existing topics. The
            `summary` and `episode_description` fields are what the topic matcher reads, so
            an episode with an empty summary will match poorly.

        Args:
            request: History, new raw data, participant IDs, and the smart-mask flag.

        Returns:
            `(Episode | None, StatusResult | None)`. See the class docstring's wait protocol
            for how callers must interpret each combination.
        """
        pass
