"""Topic-scoped fact extractor — stage 3 of the HyperMem write path.

This module mines atomic, self-contained facts from a topic and its episodes, then links them
into the hypergraph's finest layer. Facts are the units retrieval ultimately returns, so the bar
is that each one answers a query on its own, without needing its source episode for context:
"Ashwin's flight to Berlin departs on 12 March", not "the flight departs then".

Extraction runs per topic, over that topic's episodes together rather than per episode. That is
deliberate: seeing all episodes of a scenario at once lets the LLM merge repeated or
incrementally revealed information into a single `Fact` carrying several `episode_ids`, instead
of emitting near-duplicate facts per episode.

A call takes a `Topic` (supplying title, summary and `episode_ids`) and the `list[Episode]`
those IDs resolve to; callers resolve that list themselves, and unresolvable topics are skipped.
It returns `(FactExtractResult | None, list[FactHyperedgeExtractResult])`. Watch the
cardinality: **one `FactExtractResult` per topic, but one `FactHyperedgeExtractResult` per
episode**, so a topic spanning five episodes yields one fact result and up to five hyperedge
results.

The two LLM calls per topic (plus retries on validation failure) use `FACT_EXTRACTION_PROMPT`
and `FACT_ROLE_ASSIGNMENT_PROMPT` from `hypermem.prompts.fact_prompts`, with `FactHyperedge` and
`FactRole` coming from `hypermem.structure`. Unlike `TopicExtractor`, calls are independent
across topics — nothing is carried between them — so topics can safely be processed
concurrently with `asyncio.gather`.

Example:
    Mining facts for every topic produced by stage 2::

        extractor = FactExtractor(llm_provider=provider)
        episode_by_id = {episode.event_id: episode for episode in episodes}
        fact_results, fact_hyperedges = [], []
        for topic in topics:
            topic_episodes = [
                episode_by_id[episode_id]
                for episode_id in topic.episode_ids
                if episode_id in episode_by_id
            ]
            if not topic_episodes:
                continue                      # nothing to mine; skip the topic
            result, hyperedges = await extractor.extract_facts(topic, topic_episodes)
            if result:
                fact_results.append(result)
            fact_hyperedges.extend(hyperedges)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

# Approach 3.1: Use json_repair library for JSON repair
try:
    import json_repair
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False
    logger.warn("Warning: json_repair library is not installed. Standard json parsing will be used. Install with: pip install json-repair")

from hypermem.llm.llm_provider import LLMProvider
from hypermem.prompts.fact_prompts import (
    FACT_EXTRACTION_PROMPT,
    FACT_ROLE_ASSIGNMENT_PROMPT,
)
from hypermem.structure import FactHyperedge, FactRole
from hypermem.types import Episode, Fact, Topic
from hypermem.utils.logger import StructuredLogger

logger = StructuredLogger(__name__)


@dataclass
class FactExtractResult:
    """Result of Stage 1 fact extraction from a topic.

    Bundles extracted facts, reasoning, and statistics for all facts
    derived from a topic and its associated episodes.

    Attributes:
        topic_id: ID of the topic from which facts were extracted.
        facts: List of extracted Fact objects (complete statements answering queries).
        reasoning: Optional explanation of extraction decisions.
        fact_count: Number of facts extracted (computed in __post_init__).
    """
    topic_id: str
    facts: list[Fact]
    reasoning: str = ""

    def __post_init__(self) -> None:
        """Compute statistics."""
        self.fact_count = len(self.facts)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format.

        Returns:
            Dict with topic_id, fact_count, facts, and reasoning.
        """
        return {
            "topic_id": self.topic_id,
            "fact_count": self.fact_count,
            "facts": [fact.to_dict() for fact in self.facts],
            "reasoning": self.reasoning
        }
    
    def get_facts_as_text(self) -> list[str]:
        """Get text representations of all facts.

        Returns:
            List of string representations of facts.
        """
        return [fact.to_text() for fact in self.facts]


@dataclass
class RoleAssignmentResult:
    """Result of Stage 2 role and weight assignment for facts.

    Assigns semantic roles and importance weights to extracted facts
    within the context of a topic and episode.

    Attributes:
        fact_roles: Mapping of fact_id to FactRole (e.g., PRIMARY, SUPPORTING).
        fact_weights: Mapping of fact_id to importance weight (0.0-1.0).
        extraction_confidence: Confidence score for extraction quality.
        reasoning: Explanation of role and weight assignments.
    """
    fact_roles: dict[str, FactRole]  # fact_id -> role
    fact_weights: dict[str, float]     # fact_id -> weight
    extraction_confidence: float
    reasoning: str


@dataclass
class FactHyperedgeExtractResult:
    """Fact hyperedge for a topic-episode connection.

    Represents the fact extraction results as a hyperedge in the hypergraph,
    connecting facts (nodes) to a topic-episode pair (hyperedge tail).

    Attributes:
        topic_id: ID of the topic.
        episode_id: ID of the episode.
        fact_hyperedge: FactHyperedge object (or None if extraction failed).
        role_assignment_result: Optional result of role/weight assignment.
        fact_count: Number of facts in the hyperedge (computed in __post_init__).
    """
    topic_id: str
    episode_id: str
    fact_hyperedge: FactHyperedge | None

    role_assignment_result: RoleAssignmentResult | None = None
    fact_count: int = 0

    def __post_init__(self) -> None:
        """Compute statistics."""
        if self.fact_hyperedge:
            self.fact_count = len(self.fact_hyperedge.relation)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format"""
        return {
            "topic_id": self.topic_id,
            "episode_id": self.episode_id,
            "fact_count": self.fact_count,
            "fact_hyperedge": self.fact_hyperedge.model_dump() if self.fact_hyperedge else None
        }


class FactExtractor:
    """Mines atomic facts from a topic's episodes and builds the L1 fact hyperedges.

    This is stage 3, the last LLM-backed stage. It produces the L1 layer: the `Fact` nodes
    retrieval eventually surfaces to the user, and the `FactHyperedge` objects that anchor each
    fact to the episode it came from. It consumes topics from `TopicExtractor`, and its output
    feeds `HypergraphExtractor.build_hypergraph` as `fact_results` and `fact_hyperedge_results`.

    Extraction runs in two passes. `_extract_facts_stage` reads the topic and all its episodes
    and emits `Fact` objects; facts restated across episodes are merged into one fact whose
    `episode_ids` lists every source, which is why extraction is topic-scoped rather than
    episode-scoped. `_assign_fact_roles_stage` then labels each fact with a `FactRole` (`core`,
    `context`, `detail`, `temporal`, `causal`), a weight, and an overall extraction confidence,
    with unlabelled facts falling back to `DETAIL` at weight 0.5.

    `_build_fact_hyperedges` emits **one hyperedge per episode**, not per topic, with a
    deterministic ID of `fact_hyperedge_{episode_id}`; episodes contributing no facts are
    skipped. Because the ID keys on the episode alone, two topics that both mine facts from the
    same episode produce colliding IDs — `HypergraphExtractor` relies on this, merging their
    `relation` and `weights` maps into a single hyperedge at assembly time.

    Both passes validate the parsed LLM response (`_validate_fact_extraction`,
    `_validate_fact_role_assignment`) and retry with the validation errors fed back as prompt
    feedback. `json_repair` recovers malformed JSON when it is installed.

    Attributes:
        llm_provider: Provider used for both extraction and role assignment.
        llm_kwargs: Extra keyword arguments forwarded to the provider.
    """
    
    def __init__(self, llm_provider: LLMProvider = LLMProvider, **llm_kwargs: Any) -> None:  # type: ignore[assignment]
        """Initialize the fact extractor"""
        self.llm_provider = llm_provider
        self.llm_kwargs = llm_kwargs
    
    def _format_topic_context(self, topic: Topic) -> tuple[str, str, str]:
        """
        Format topic context

        Args:
            topic: Topic object

        Returns:
            (topic_id, topic_title, topic_summary)
        """
        return topic.topic_id, topic.title, topic.summary
    
    def _format_episodes_content(self, episodes: list[Episode]) -> str:
        """
        Format episode list content

        Args:
            episodes: List of Episodes

        Returns:
            Formatted text
        """
        lines = []

        for i, episode in enumerate(episodes):
            lines.append(f"--- Episode {i+1} (ID: episode_{i+1}) ---")

            # Subject
            if episode.subject:
                lines.append(f"Subject: {episode.subject}")

            # Summary
            if episode.summary:
                lines.append(f"Summary: {episode.summary}")

            # Episodic memory
            if episode.episode_description:
                lines.append(f"Episode: {episode.episode_description}")

            # Keywords
            if episode.keywords:
                lines.append(f"Keywords: {', '.join(episode.keywords)}")

            # Original data
            if episode.original_data:
                lines.append("Original Content:")
                for j, data in enumerate(episode.original_data):
                    if isinstance(data, dict):
                        if 'content' in data and 'speaker_name' in data:
                            lines.append(f"  [{j+1}] {data.get('speaker_name', 'Unknown')}: {data.get('content', '')}")
                        elif 'text' in data:
                            lines.append(f"  [{j+1}] {data.get('text', '')}")
                        else:
                            lines.append(f"  [{j+1}] {json.dumps(data, ensure_ascii=False)}")
                    else:
                        lines.append(f"  [{j+1}] {data}")

            lines.append("")  # Blank line separator

        return "\n".join(lines)
    
    def _format_facts(self, facts: list[Fact]) -> str:
        """
        Format fact list as text

        Args:
            facts: List of facts

        Returns:
            Formatted text
        """
        lines = []
        for i, fact in enumerate(facts):
            lines.append(f"--- Fact {i+1} ---")
            lines.append(f"ID: {fact.fact_id}")
            lines.append(f"Content: {fact.content}")
            lines.append(f"Episode IDs: {', '.join(fact.episode_ids)}")
            lines.append(f"Confidence: {fact.confidence}")
            if fact.temporal:
                lines.append(f"Temporal: {fact.temporal}")
            if fact.spatial:
                lines.append(f"Spatial: {fact.spatial}")
            if fact.keywords:
                lines.append(f"Keywords: {', '.join(fact.keywords)}")
            if fact.query_patterns:
                lines.append(f"Query Patterns: {fact.query_patterns}")
            lines.append("")
        return "\n".join(lines)
    
    def _get_reference_time(self, episodes: list[Episode]) -> str:
        """
        Get reference time (use the latest episode timestamp)

        Args:
            episodes: List of Episodes

        Returns:
            Reference time string
        """
        if not episodes:
            return "Not specified"

        # Find the latest timestamp
        latest_timestamp = None
        for episode in episodes:
            if episode.timestamp:
                if latest_timestamp is None or episode.timestamp > latest_timestamp:
                    latest_timestamp = episode.timestamp
        
        if latest_timestamp:
            if isinstance(latest_timestamp, datetime):
                return latest_timestamp.strftime("%Y-%m-%d %H:%M:%S")
            return str(latest_timestamp)
        
        return "Not specified"
    
    def _validate_fact_extraction(
        self,
        data: dict[str, Any],
        valid_episode_ids: set[str]
    ) -> tuple[bool, list[str]]:
        """
        Validate the correctness of fact extraction results

        Args:
            data: JSON data returned by the LLM
            valid_episode_ids: Set of valid episode IDs

        Returns:
            (is_valid, error_list)
        """
        errors = []
        
        # Check required fields
        if "facts" not in data:
            errors.append("Missing required field 'facts'")
            return False, errors

        facts = data.get("facts", [])

        # Check if facts is a list
        if not isinstance(facts, list):
            errors.append("'facts' must be a list type")
            return False, errors

        # Check that at least one fact was extracted
        if len(facts) == 0:
            errors.append("At least one fact must be extracted")
            return False, errors

        # Check required fields for each fact
        fact_ids = set()
        for i, fact in enumerate(facts):
            if not isinstance(fact, dict):
                errors.append(f"Fact #{i+1} must be a dict type")
                continue

            # Check required fields
            required_fields = ["fact_id", "content", "episode_ids"]
            for field in required_fields:
                if field not in fact:
                    errors.append(f"Fact #{i+1} is missing required field '{field}'")
                elif not fact[field]:
                    errors.append(f"Fact #{i+1} field '{field}' cannot be empty")

            # Check fact_id uniqueness
            fact_id = fact.get("fact_id", "")
            if fact_id in fact_ids:
                errors.append(f"Fact ID '{fact_id}' is duplicated")
            fact_ids.add(fact_id)

            # Check if episode_ids are valid
            episode_ids_list = fact.get("episode_ids", [])
            if not isinstance(episode_ids_list, list):
                errors.append(f"Fact '{fact_id}' 'episode_ids' must be a list type")
            else:
                for ep_id in episode_ids_list:
                    if ep_id not in valid_episode_ids:
                        errors.append(f"Fact '{fact_id}' references non-existent episode '{ep_id}'")

            # Check optional field types
            if "keywords" in fact and fact["keywords"] is not None:
                if not isinstance(fact["keywords"], list):
                    errors.append(f"Fact '{fact_id}' 'keywords' must be a list type")

            if "query_patterns" in fact and fact["query_patterns"] is not None:
                if not isinstance(fact["query_patterns"], list):
                    errors.append(f"Fact '{fact_id}' 'query_patterns' must be a list type")
        
        return len(errors) == 0, errors
    
    async def _extract_facts_stage(
        self,
        topic: Topic,
        episodes: list[Episode]
    ) -> FactExtractResult:
        """
        Stage 1: Fact extraction (with retry mechanism)

        Args:
            topic: Topic object
            episodes: Associated Episode list

        Returns:
            Fact extraction result
        """
        logger.info(f"[Stage1] Starting fact extraction - Topic: {topic.topic_id}, Episodes: {len(episodes)}")

        topic_id, topic_title, topic_summary = self._format_topic_context(topic)
        episodes_content = self._format_episodes_content(episodes)
        reference_time = self._get_reference_time(episodes)
        # Build simple_id <-> real_id mapping
        simple_to_real = {f"episode_{i+1}": ep.event_id for i, ep in enumerate(episodes)}
        valid_episode_ids = set(simple_to_real.keys())  # Validate against simple IDs

        prompt = FACT_EXTRACTION_PROMPT.format(
            topic_id=topic_id,
            topic_title=topic_title,
            topic_summary=topic_summary,
            episodes_content=episodes_content,
            reference_time=reference_time
        )
        
        # Print initial input (with length limit)
        logger.info("\n" + "="*80)
        logger.info("[Stage 1] LLM Input - Fact Extraction")
        logger.info("="*80)
        max_display_length = 1500
        if len(prompt) > max_display_length:
            logger.info(prompt[:max_display_length])
            logger.info(f"\n... (truncated, total length: {len(prompt)} characters)")
        else:
            logger.info(prompt)
        logger.info("="*80)
        
        attempt = 0
        last_feedback = None

        while True:
            try:
                attempt += 1

                # Build current prompt: original prompt + optional validation feedback
                if last_feedback:
                    current_prompt = prompt + f"\n\n[IMPORTANT] Previous attempt failed with the following errors, please fix:\n{last_feedback}"
                else:
                    current_prompt = prompt

                # Enable JSON Mode, forcing LLM to return valid JSON
                resp = await self.llm_provider.generate(
                    current_prompt,
                    response_format={"type": "json_object"}
                )

                # Print output
                logger.info("\n" + "="*80)
                logger.info(f"[Stage 1] LLM Output (attempt {attempt})")
                logger.info("="*80)
                logger.info(resp)
                logger.info("="*80)

                # JSON mode should guarantee valid JSON; use json_repair as fallback
                try:
                    data = json.loads(resp)
                except json.JSONDecodeError:
                    if HAS_JSON_REPAIR:
                        data = json_repair.loads(resp)
                    else:
                        raise
                
                # Validate output correctness
                is_valid, validation_errors = self._validate_fact_extraction(data, valid_episode_ids)

                if not is_valid:
                    error_msg = "Fact extraction validation errors:\n" + "\n".join(validation_errors)
                    raise ValueError(error_msg)
                
                # Validation passed, parse fact list
                facts = []
                for item in data.get("facts", []):
                    # Generate UUID-format fact_id
                    fact_id_val = f"fact_{str(uuid.uuid4())}"

                    # Handle spatial field: LLM may return a list, needs conversion to string
                    spatial = item.get("spatial")
                    if isinstance(spatial, list):
                        spatial = ', '.join(str(s) for s in spatial) if spatial else None

                    # Handle temporal field: LLM may return a list, needs conversion to string
                    temporal = item.get("temporal")
                    if isinstance(temporal, list):
                        temporal = ', '.join(str(t) for t in temporal) if temporal else None

                    # Map simple episode IDs back to real UUIDs
                    raw_episode_ids = item.get("episode_ids", [])
                    real_episode_ids = [simple_to_real.get(eid, eid) for eid in raw_episode_ids]

                    fact = Fact(
                        fact_id=fact_id_val,
                        content=item.get("content", ""),
                        episode_ids=real_episode_ids,
                        topic_id=topic_id,
                        confidence=item.get("confidence", 0.8),
                        temporal=temporal,
                        spatial=spatial,
                        keywords=item.get("keywords", []),
                        query_patterns=item.get("query_patterns", []),
                        timestamp=datetime.now()
                    )
                    facts.append(fact)
                
                reasoning = data.get("reasoning", "")
                
                logger.info(f"[Stage1] Extracted {len(facts)} facts (attempt {attempt})")
                logger.info(f"  OK: Fact extraction validation passed (attempt {attempt})")
                
                return FactExtractResult(
                    topic_id=topic_id,
                    facts=facts,
                    reasoning=reasoning
                )
                
            except (json.JSONDecodeError, ValueError, Exception) as e:
                logger.error(f"  Attempt {attempt} failed: {type(e).__name__}")
                logger.error(f"  Error details: {str(e)}")

                # Record feedback for next attempt (injected into original prompt, not accumulated)
                if isinstance(e, json.JSONDecodeError):
                    last_feedback = "JSON parsing failed. Please provide valid JSON format."
                elif isinstance(e, ValueError) and "validation errors" in str(e):
                    last_feedback = str(e) + f"\n\nAvailable episode IDs: {', '.join(valid_episode_ids)}"
                else:
                    last_feedback = f"Processing error: {str(e)}\n\nPlease check the output format and retry."

    def _validate_fact_role_assignment(
        self,
        data: dict[str, Any],
        facts: list[Fact]
    ) -> tuple[bool, list[str]]:
        """
        Validate the correctness of role assignment results

        Args:
            data: JSON data returned by the LLM
            facts: List of facts

        Returns:
            (is_valid, error_list)
        """
        errors = []
        
        # Check required fields
        if "fact_roles" not in data:
            errors.append("Missing required field 'fact_roles'")
            return False, errors

        # extraction_confidence is optional, defaults to 0.8 in parsing

        fact_roles_list = data.get("fact_roles", [])

        if not isinstance(fact_roles_list, list):
            errors.append("'fact_roles' must be a list type")
            return False, errors

        # Build fact ID set
        fact_ids = {fact.fact_id for fact in facts}

        # Valid role enum values
        valid_roles = {role.value for role in FactRole}

        # Check each role assignment
        assigned_fact_ids = set()
        for i, item in enumerate(fact_roles_list):
            if not isinstance(item, dict):
                errors.append(f"Role assignment item #{i+1} must be a dict type")
                continue

            fact_id = item.get("fact_id", "")
            if not fact_id:
                errors.append(f"Role assignment item #{i+1} is missing 'fact_id'")
                continue

            assigned_fact_ids.add(fact_id)

            # Check role field
            role = item.get("role", "")
            if not role:
                errors.append(f"Fact '{fact_id}' is missing 'role' field")
            elif role not in valid_roles:
                errors.append(f"Fact '{fact_id}' has invalid role '{role}'. Valid roles: {', '.join(valid_roles)}")

            # Check weight field (optional, defaults to 0.5 in parsing)
            weight = item.get("weight")
            if weight is not None:
                try:
                    weight_float = float(weight)
                    if not (0.0 <= weight_float <= 1.0):
                        errors.append(f"Fact '{fact_id}' weight must be in the range [0.0, 1.0]")
                except (ValueError, TypeError):
                    errors.append(f"Fact '{fact_id}' weight must be a numeric type")

        # Check extraction_confidence
        extraction_confidence = data.get("extraction_confidence")
        if extraction_confidence is not None:
            try:
                confidence_float = float(extraction_confidence)
                if not (0.0 <= confidence_float <= 1.0):
                    errors.append("extraction_confidence must be in the range [0.0, 1.0]")
            except (ValueError, TypeError):
                errors.append("extraction_confidence must be a numeric type")
        
        return len(errors) == 0, errors
    
    async def _assign_fact_roles_stage(
        self,
        topic: Topic,
        facts: list[Fact]
    ) -> RoleAssignmentResult:
        """
        Stage 2: Role assignment (with retry mechanism)

        Args:
            topic: Topic object
            facts: List of facts

        Returns:
            Role assignment result
        """
        logger.info(f"[Stage2] Starting role assignment - Fact count: {len(facts)}")

        topic_id, topic_title, topic_summary = self._format_topic_context(topic)
        facts_text = self._format_facts(facts)
        
        prompt = FACT_ROLE_ASSIGNMENT_PROMPT.format(
            topic_id=topic_id,
            topic_title=topic_title,
            topic_summary=topic_summary,
            facts=facts_text
        )
        
        # Print initial input
        logger.info("\n" + "="*80)
        logger.info("[Stage 2] LLM Input - Role Assignment")
        logger.info("="*80)
        max_display_length = 1500
        if len(prompt) > max_display_length:
            logger.info(prompt[:max_display_length])
            logger.info(f"\n... (truncated, total length: {len(prompt)} characters)")
        else:
            logger.info(prompt)
        logger.info("="*80)
        
        attempt = 0
        last_feedback = None

        while True:
            try:
                attempt += 1

                # Build current prompt: original prompt + optional validation feedback
                if last_feedback:
                    current_prompt = prompt + f"\n\n[IMPORTANT] Previous attempt failed with the following errors, please fix:\n{last_feedback}"
                else:
                    current_prompt = prompt

                # Enable JSON Mode, forcing LLM to return valid JSON
                resp = await self.llm_provider.generate(
                    current_prompt,
                    response_format={"type": "json_object"}
                )

                logger.info("\n" + "="*80)
                logger.info(f"[Stage 2] LLM Output (attempt {attempt})")
                logger.info("="*80)
                logger.info(resp)
                logger.info("="*80)

                # JSON mode should guarantee valid JSON; use json_repair as fallback
                try:
                    data = json.loads(resp)
                except json.JSONDecodeError:
                    if HAS_JSON_REPAIR:
                        data = json_repair.loads(resp)
                    else:
                        raise
                
                is_valid, validation_errors = self._validate_fact_role_assignment(data, facts)
                
                if not is_valid:
                    error_msg = "Role assignment validation errors:\n" + "\n".join(validation_errors)
                    raise ValueError(error_msg)
                
                # Parse roles and weights
                # Build mapping from LLM-returned fact_id to actual fact_id
                llm_id_to_actual = {}
                for i, fact in enumerate(facts):
                    llm_id = f"fact_{i+1}"  # LLM typically returns fact_1, fact_2, ...
                    llm_id_to_actual[llm_id] = fact.fact_id

                fact_roles = {}
                fact_weights = {}

                for item in data.get("fact_roles", []):
                    llm_fact_id = item.get("fact_id", "")
                    # Convert to actual fact_id
                    actual_fact_id = llm_id_to_actual.get(llm_fact_id, llm_fact_id)

                    role_str = item.get("role", "detail")
                    weight = item.get("weight", 0.5)

                    try:
                        role = FactRole(role_str)
                    except ValueError:
                        logger.warn(f"[Stage2] Unknown role type: {role_str}, using default value 'detail'")
                        role = FactRole.DETAIL

                    fact_roles[actual_fact_id] = role
                    fact_weights[actual_fact_id] = float(weight)
                
                extraction_confidence = float(data.get("extraction_confidence", 0.8))
                reasoning = data.get("reasoning", "")
                
                logger.info(f"[Stage2] Completed role assignment - {len(fact_roles)} facts (attempt {attempt})")
                logger.info(f"  OK: Role assignment validation passed (attempt {attempt})")
                
                return RoleAssignmentResult(
                    fact_roles=fact_roles,
                    fact_weights=fact_weights,
                    extraction_confidence=extraction_confidence,
                    reasoning=reasoning
                )
                
            except (json.JSONDecodeError, ValueError, Exception) as e:
                logger.error(f"  Attempt {attempt} failed: {type(e).__name__}")
                logger.error(f"  Error details: {str(e)}")

                valid_roles_str = ', '.join([role.value for role in FactRole])
                if isinstance(e, json.JSONDecodeError):
                    last_feedback = "JSON parsing failed. Please provide valid JSON format."
                elif isinstance(e, ValueError) and "validation errors" in str(e):
                    last_feedback = str(e) + f"\n\nValid roles: {valid_roles_str}"
                else:
                    last_feedback = f"Processing error: {str(e)}\n\nPlease check the output format and retry."
    
    def _build_fact_hyperedges(
        self,
        topic: Topic,
        facts: list[Fact],
        role_result: RoleAssignmentResult
    ) -> list[FactHyperedgeExtractResult]:
        """
        Build fact hyperedges (one hyperedge per episode)

        Args:
            topic: Topic object
            facts: List of facts
            role_result: Role assignment result

        Returns:
            List of fact hyperedge results
        """
        hyperedge_results = []

        # Build one hyperedge for each episode
        for episode_id in topic.episode_ids:
            # Find facts associated with this episode
            related_facts = [
                fact for fact in facts
                if episode_id in fact.episode_ids
            ]

            if not related_facts:
                continue

            # Build role mapping and weight mapping
            relation_map = {}
            weights_map = {}

            for fact in related_facts:
                fact_id = fact.fact_id
                role = role_result.fact_roles.get(fact_id, FactRole.DETAIL)
                weight = role_result.fact_weights.get(fact_id, 0.5)

                relation_map[fact_id] = role.value
                weights_map[fact_id] = weight

            # Generate hyperedge ID
            hyperedge_id = f"fact_hyperedge_{episode_id}"

            # Create fact hyperedge
            fact_hyperedge = FactHyperedge(
                id=hyperedge_id,
                relation=relation_map,
                weights=weights_map,
                episode_node_id=episode_id,
                created_at=datetime.now(),
                extraction_confidence=role_result.extraction_confidence
            )
            
            hyperedge_result = FactHyperedgeExtractResult(
                topic_id=topic.topic_id,
                episode_id=episode_id,
                fact_hyperedge=fact_hyperedge,
                role_assignment_result=role_result
            )
            
            hyperedge_results.append(hyperedge_result)
        
        return hyperedge_results
    
    async def extract_facts(
        self,
        topic: Topic,
        episodes: list[Episode]
    ) -> tuple[FactExtractResult | None, list[FactHyperedgeExtractResult]]:
        """Mine facts from a topic's episodes and build one fact hyperedge per episode.

        WHAT IT EXTRACTS
            Self-contained `Fact` statements — each answerable without its source episode —
            merged across episodes where the same information recurs, then labelled with a
            `FactRole` and an importance weight.

        HOW IT FEEDS THE NEXT STAGE
            Both return values pass directly to `HypergraphExtractor.build_hypergraph`:
            `fact_results=[...]` becomes the L1 nodes, `fact_hyperedge_results=[...]` becomes
            their links. At assembly, `Fact.episode_ids` is the join key against the merged
            hyperedge map, and each fact's role is read back out of
            `fact_hyperedge.relation[fact_id]`, defaulting to `"detail"`.

        Args:
            topic: Topic supplying context and the set of episodes to mine.
            episodes: Episodes resolved from `topic.episode_ids`. Callers resolve these; a
                topic whose episodes cannot be resolved should be skipped, not passed empty.

        Returns:
            `(FactExtractResult, list[FactHyperedgeExtractResult])`. When stage 1 finds no
            facts, returns the empty `FactExtractResult` and `[]` without running stage 2 —
            so an empty hyperedge list does not by itself indicate an error.

        Note:
            LLM and validation failures inside either stage propagate to the caller after the
            internal retries are exhausted. `stage2_hypergraph_extraction.py` wraps this call
            in its own retry loop and continues to the next topic on final failure.
        """
        logger.info(f"[FactExtractor] Starting two-stage fact extraction - Topic: {topic.topic_id}")

        # ========== Stage 1: Fact Extraction ==========
        fact_result = await self._extract_facts_stage(topic, episodes)

        if not fact_result.facts:
            logger.warn("[FactExtractor] No facts were extracted")
            return fact_result, []

        # ========== Stage 2: Role Assignment ==========
        role_result = await self._assign_fact_roles_stage(topic, fact_result.facts)

        # ========== Build Fact Hyperedges ==========
        hyperedge_results = self._build_fact_hyperedges(
            topic, fact_result.facts, role_result
        )

        logger.info(f"[FactExtractor] Extraction complete - Facts: {fact_result.fact_count}, Hyperedges: {len(hyperedge_results)}")

        return fact_result, hyperedge_results
