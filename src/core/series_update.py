"""After a dubbed episode: what it settled for the next episodes of the series (Spec 006).

Glossary (respellings, English phonemes), subtitle terms and forms of address per language, and the voice bank.
"""

import logging
from typing import Dict

from config import GLOSSARY_MODE
from core.episode import EpisodeState
from core.series_memory import SeriesMemory

logger = logging.getLogger(__name__)


def glossary_key(target_langs) -> str:
    """Respellings depend on the target languages; English phonemes do not."""
    return "cmu" if GLOSSARY_MODE == "phonemes" else SeriesMemory.lang_key(target_langs)


def bank_update(episode: EpisodeState, script, tts):
    """What this episode tells the voice bank: every speaker with at least 3 lines (Spec 006, 4.6)."""
    lines: Dict[str, int] = {}
    for s in script:
        lines[s["speaker"]] = lines.get(s["speaker"], 0) + 1
    audition = getattr(tts, "audition", {}) or {}
    designed = getattr(tts, "designed", set()) or set()
    update = {}
    for spk, count in lines.items():
        if count < 3 or spk == "unknown":
            continue
        refs = (getattr(tts, "speaker_refs", {}) or {}).get(spk) or []
        info = (episode.speaker_info or {}).get(spk) or {}
        update[spk] = {
            "person": episode.voice_matches.get(spk),
            "print": episode.voiceprints.get(spk),
            "shout_print": episode.shout_prints.get(spk),
            "profile": {
                "name": info.get("name"),
                "gender": info.get("gender"),
                "desc": info.get("desc"),
                "gender_measured": bool(info.get("gender_measured")),
                "gender_hz": info.get("gender_hz"),
            },
            "clips": [
                (p, audition.get(p), (episode.ref_quality or {}).get(p), episode.ref_energy.get(p))
                for p in refs
                if p not in designed and audition.get(p) is not None
            ],
        }
    return update


def remember_series(episode: EpisodeState, script, tts):
    """Stores what this episode settled for the next episodes of the series (Spec 006). Never fails the task."""
    if not episode.series:
        return
    try:
        ctx = episode.global_context or {}
        glossary = (ctx.get("phonemes") if GLOSSARY_MODE == "phonemes" else ctx.get("glossary")) or {}
        text = " ".join(s.get("text_en", "") for s in script).lower()
        used = [t for t in glossary if t.lower() in text]
        key = glossary_key(episode.target_langs)
        episode.series.save_glossary(key, glossary, used, replace=ctx.get("glossary_replaced") or [])
        if GLOSSARY_MODE != "phonemes" and ctx.get("name_phonemes"):
            episode.series.save_glossary("cmu", ctx["name_phonemes"], used)
    except Exception as e:
        logger.warning(f"Series memory: could not save the glossary ({e})")
    try:
        text = " ".join(s.get("text_en", "") for s in script).lower()
        for lang, found in (episode.episode_terms or {}).items():
            known = (episode.global_context or {}).get("terms", {}).get(lang) or {}
            used = [t for t in known if t.lower() in text]
            episode.series.save_terms(lang, found.get("terms") or {}, found.get("address") or {}, used)
    except Exception as e:
        logger.warning(f"Series memory: could not save the terms ({e})")
    try:
        episode.series.save_voices(bank_update(episode, script, tts))
    except Exception as e:
        logger.warning(f"Series memory: could not save the voice bank ({e})")
