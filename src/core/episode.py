"""What one run learns about the video it dubs, shared by the stages of the pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EpisodeState:
    """The state of one video's run. Every stage reads it and adds what it finds; nothing here outlives the task
    except what ``series_update`` stores in the series memory (Spec 006)."""

    target_langs: List[str]
    media_info: Dict[str, Any] = field(default_factory=dict)  # show/episode or movie, synopsis, cast (Stage 2b)
    series: Optional[Any] = None  # SeriesMemory of the episode's show (Spec 006)
    voiceprints: Dict[str, List[float]] = field(default_factory=dict)  # speaker -> diarization centroid
    shout_prints: Dict[str, List[float]] = field(default_factory=dict)  # speaker -> centroid of its merged shouting
    voice_matches: Dict[str, str] = field(default_factory=dict)  # speaker -> person of the voice bank
    speaker_info: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # speaker -> name, gender, desc (Stage 3)
    global_context: Dict[str, Any] = field(default_factory=dict)  # summary, glossary, terms, phonemes (Stage 3, 5a)
    speaker_refs: Dict[str, List[str]] = field(default_factory=dict)  # speaker -> reference clips, best first
    ref_quality: Dict[str, float] = field(default_factory=dict)  # reference clip -> quality for the voice bank
    ref_energy: Dict[str, str] = field(default_factory=dict)  # reference clip -> energy class (Spec 001, 2.4)
    episode_terms: Dict[str, Dict[str, Dict[str, str]]] = field(default_factory=dict)  # lang -> terms, address
