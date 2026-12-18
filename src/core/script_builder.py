"""Stage 2a: the script, built from Whisper segments and the diarization (Spec 001, 2.2a).

Pure functions: segments in, dialogue units out. Each unit is a whole sentence of one speaker with a time budget
(``max_end``/``min_start`` slack into the silence around it).
"""

import logging
import re
from typing import Dict, List

from config import MERGE_MAX_GAP, MERGE_MAX_DURATION, MIN_SEGMENT_DURATION, SENTENCE_MAX_GAP, SENTENCE_MAX_DURATION
from config import SLACK_AFTER_MAX, SLACK_BEFORE_MAX, SLACK_GUARD
from core import script_check
from core.subtitles import missing_speech, parse_srt, timing_matches
from utils import clean_srt, count_syllables

logger = logging.getLogger(__name__)

# A capitalised run of words (names of people, robots, teams), as written in the script or the subtitles
NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:[ -](?:[A-Z][a-z]+|[A-Z]{2,}))+)\b")


def script_names(script: List[Dict], subtitles: str = "") -> List[str]:
    """Multi-word capitalised names of the script and the reference subtitles, for the glossary (Spec 001, 2.3).

    The LLM only noticed some of them: S01E03 had no glossary entry for "Chuck Pitzer".
    """
    text = " ".join(s.get("text_en", "") for s in script) + " " + clean_srt(subtitles or "")
    counts: Dict[str, int] = {}
    for match in NAME_RE.finditer(text):
        counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return [n for n, _ in sorted(counts.items(), key=lambda x: -x[1])][:60]


def dominant_speaker(diar, start, end):
    """Speaker with the largest total overlap with [start, end], or 'unknown'."""
    overlap = {}
    for d in diar:
        o = min(end, d["end"]) - max(start, d["start"])
        if o > 0:
            overlap[d["speaker"]] = overlap.get(d["speaker"], 0.0) + o
    return max(overlap, key=overlap.get) if overlap else "unknown"


def merge_short_lines(lines):
    """Joins lines shorter than MIN_SEGMENT_DURATION with a same-speaker neighbour.

    A 0.3-0.8 s slot cannot hold a translated sentence, so the LLM trims it to a fragment ("O!") or the TTS
    squeezes it into a clipped word. Speaking it together with the adjacent line fixes both.
    """
    out = []
    for line in lines:
        line = dict(line)
        if out:
            prev = out[-1]
            if (
                line["end"] - line["start"] < MIN_SEGMENT_DURATION
                and prev["speaker"] == line["speaker"]
                and line["end"] - prev["start"] <= MERGE_MAX_DURATION
                and len(prev["text"]) + len(line["text"]) < 400
            ):
                prev["text"] = prev["text"].strip() + " " + line["text"].strip()
                prev["end"] = line["end"]
                prev["parts"] = (prev.get("parts") or []) + (line.get("parts") or [])
                continue
        out.append(line)

    # A short first line has nobody before it: join it forward instead
    if len(out) > 1 and out[0]["end"] - out[0]["start"] < MIN_SEGMENT_DURATION:
        first, nxt = out[0], out[1]
        if first["speaker"] == nxt["speaker"] and nxt["end"] - first["start"] <= MERGE_MAX_DURATION:
            nxt["text"] = first["text"].strip() + " " + nxt["text"].strip()
            nxt["start"] = first["start"]
            nxt["parts"] = (first.get("parts") or []) + (nxt.get("parts") or [])
            out.pop(0)
    return out


def clamp_stretched(segment, diar=None):
    """Shortens a segment whose length is far beyond what its words can take.

    Whisper sometimes stretches a short line over music ("Ready for battle" over 25 s); the dub would then be
    timed against a slot nobody speaks in. The window is put where the diarization hears speech in the segment,
    not at its start: "That's the heart of a galaxy" was stretched over 16 s of music before it (Spec 001, 2.2a).
    """
    words = count_syllables(segment.get("text", ""), "en")
    cap = max(2.0, 1.0 + words / 3.0)
    start, end = segment["start"], segment["end"]
    if end - start <= cap:
        return segment
    turns = [(max(start, d["start"]), min(end, d["end"])) for d in diar or [] if d["end"] > start and d["start"] < end]

    def speech(s):
        return sum(max(0.0, min(s + cap, b) - max(s, a)) for a, b in turns)

    best = start
    for a, b in turns:
        for s in (a, b - cap):
            s = min(max(start, s), end - cap)
            if speech(s) > speech(best) + 0.05:
                best = s
    if best != start:
        logger.info(
            f"Stretched segment: [{start:.1f}-{end:.1f}] -> [{best:.1f}-{best + cap:.1f}] '{segment.get('text', '')[:40]}'"
        )
    return dict(segment, start=best, end=best + cap)


def drop_unheard_gap_segments(trans, diar, cues):
    """A gap-pass segment nobody is heard speaking in (no diarized speech, no subtitle cue) is a Whisper
    hallucination over music: "We'll be right back." (Spec 001, 2.2)."""
    kept = []
    for t in trans:
        if t.get("gap"):
            dur = max(0.01, t["end"] - t["start"])
            spoken = sum(max(0.0, min(t["end"], d["end"]) - max(t["start"], d["start"])) for d in diar or [])
            cued = any(min(t["end"], c_end) - max(t["start"], c_start) > 0 for c_start, c_end, _ in cues or [])
            if spoken < 0.3 * dur and not cued:
                logger.info(f"Whisper gap pass: dropped [{t['start']:.1f}-{t['end']:.1f}] '{t['text']}', nobody speaks there")
                continue
        kept.append(t)
    return kept


def ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?…][\"')\]]*\s*$", text.strip()))


def joins(curr, nxt):
    """Same speaker, and either a short pause or a sentence that continues (Spec 001, 2.2a)."""
    if nxt["speaker"] != curr["speaker"] or len(curr["text"]) + len(nxt["text"]) >= 600:
        return False
    gap = nxt["start"] - curr["end"]
    merged_duration = nxt["end"] - curr["start"]
    if gap < 0:
        return False
    if gap < MERGE_MAX_GAP and merged_duration <= MERGE_MAX_DURATION:
        return True
    return not ends_sentence(curr["text"]) and gap < SENTENCE_MAX_GAP and merged_duration <= SENTENCE_MAX_DURATION


def segment_parts(seg) -> List[Dict]:
    """What a script line remembers of its Whisper segments for the script check (Spec 001, 2.2c)."""
    return [
        {
            "text": seg.get("text", ""),
            "hearings": seg.get("hearings") or {},
            "unsure": bool(seg.get("unsure")),
            "moved_from": seg.get("speaker_moved_from"),
        }
    ]


def fit_tiny_slots(lines):
    """Lengthens a unit far shorter than its words take into the silence around it (Spec 001, 2.2a step 4)."""
    for i, s in enumerate(lines):
        natural = count_syllables(s.get("text", ""), "en") / 5.0
        if s["end"] - s["start"] >= natural / 2:
            continue
        nxt = lines[i + 1]["start"] - SLACK_GUARD if i + 1 < len(lines) else s["start"] + natural
        prv = lines[i - 1]["end"] + SLACK_GUARD if i > 0 else 0.0
        end = max(s["end"], min(s["start"] + natural, nxt))
        start = min(s["start"], max(end - natural, prv))
        if (start, end) != (s["start"], s["end"]):
            logger.info(
                f"Tiny slot: [{s['start']:.2f}-{s['end']:.2f}] -> [{start:.2f}-{end:.2f}] for '{s.get('text', '')[:40]}'"
            )
            s["start"], s["end"] = start, end
    return lines


def create_script(diar, trans):
    raw_script = []
    for t in trans:
        t = clamp_stretched(t, diar)
        # The script check (Spec 001, 2.2c) may have moved the segment to the speaker its voice is
        spk = t.get("speaker") or dominant_speaker(diar, t["start"], t["end"])
        raw_script.append({**t, "speaker": spk, "parts": segment_parts(t)})

    if not raw_script:
        return []

    merged = []
    curr = raw_script[0]
    for i in range(1, len(raw_script)):
        nxt = raw_script[i]
        if joins(curr, nxt):
            curr["text"] = curr["text"].strip() + " " + nxt["text"].strip()
            curr["end"] = nxt["end"]
            curr["parts"] = curr["parts"] + nxt["parts"]
            if "avg_logprob" in curr and "avg_logprob" in nxt:
                curr["avg_logprob"] = (curr["avg_logprob"] + nxt["avg_logprob"]) / 2
        else:
            merged.append(curr)
            curr = nxt
    merged.append(curr)
    merged = fit_tiny_slots(merge_short_lines(merged))

    script = []
    for i, s in enumerate(merged):
        # Silence until the next speech (any speaker) can absorb a slightly longer translation
        gap_after = merged[i + 1]["start"] - s["end"] if i + 1 < len(merged) else SLACK_AFTER_MAX + SLACK_GUARD
        slack_after = min(max(gap_after - SLACK_GUARD, 0.0), SLACK_AFTER_MAX)
        # A long take may also start a little early, in the silence before the line
        gap_before = s["start"] - merged[i - 1]["end"] if i > 0 else s["start"] + SLACK_GUARD
        slack_before = min(max(gap_before - SLACK_GUARD, 0.0), SLACK_BEFORE_MAX)
        parts = s.get("parts") or []
        line = {k: v for k, v in s.items() if k not in ("parts", "hearings", "unsure", "speaker_moved_from")}
        line.update(
            {
                "speaker": s["speaker"],
                "text_en": s["text"].strip(),
                "avg_logprob": s.get("avg_logprob", 0),
                "index": i,
                "max_end": s["end"] + slack_after,
                "min_start": s["start"] - slack_before,
            }
        )
        if any(p.get("unsure") for p in parts):
            line["asr_unsure"] = True
            hearings = script_check.line_hearings(parts)
            if hearings:
                line["asr_hearings"] = hearings
        moved = sorted({p["moved_from"] for p in parts if p.get("moved_from")})
        if moved:
            line["speaker_moved"] = ",".join(moved)
        script.append(line)
    return script


def drop_hallucinations(script):
    """Lines the corrector marked as Whisper hallucinations are not dubbed (Spec 001, 2.2c step 4)."""
    kept = [s for s in script if s.get("asr") != "hallucination"]
    if len(kept) == len(script):
        return script
    for s in script:
        if s.get("asr") == "hallucination":
            logger.info(f"ASR check: [{s['start']:.1f}s] '{s['text_en']}' is a Whisper hallucination, not dubbed")
    for i, s in enumerate(kept):
        s["index"] = i
    return kept


def trim_repeated_words(script):
    """Drops words a corrected line repeats at the start of the same speaker's next line (Spec 001, 2.2c step 4).

    The second hearing of an unsure line often hears into the next line: "...learning their ABCs." followed by
    "ABCs. She was learning how to KO the competition." was dubbed with the word twice.
    """

    def norm(token):
        return "".join(ch for ch in token.lower() if ch.isalnum())

    for prev, line in zip(script, script[1:]):
        if prev.get("asr") not in ("fixed", "guessed") or prev.get("speaker") != line.get("speaker"):
            continue
        if line["start"] - prev["end"] > SENTENCE_MAX_GAP:
            continue
        tail = [norm(t) for t in prev["text_en"].split()]
        tokens = line["text_en"].split()
        head = [norm(t) for t in tokens]
        for k in range(min(6, len(tail), len(head) - 1), 0, -1):
            if tail[-k:] == head[:k] and all(head[:k]):
                rest = " ".join(tokens[k:])
                logger.info(f"ASR check: [{line['start']:.1f}s] drops '{' '.join(tokens[:k])}' repeated from the line before")
                line["text_en"] = rest[:1].upper() + rest[1:]
                break


def add_missing_speech(trans, content: str, diar=None):
    """Speech of the reference subtitles that Whisper did not hear joins the transcription (Spec 001, 2.3), where
    diarization hears somebody speak during the cue (a credit or a sign is not speech)."""
    cues = parse_srt(content)
    if not cues or not trans:
        return trans
    if not timing_matches(trans, cues):
        logger.info("Reference subtitles are not timed to this audio: not used to find missing speech")
        return trans
    missing = missing_speech(trans, cues)
    if diar:
        heard = []
        for seg in missing:
            dur = max(0.01, seg["end"] - seg["start"])
            spoken = sum(max(0.0, min(seg["end"], d["end"]) - max(seg["start"], d["start"])) for d in diar)
            if spoken < 0.3 * dur:
                logger.info(f"Subtitles: cue at {seg['start']:.1f}s not added, nobody speaks there: '{seg['text'][:60]}'")
            else:
                heard.append(seg)
        missing = heard
    for seg in missing:
        logger.info(f"Subtitles: speech Whisper missed at {seg['start']:.1f}-{seg['end']:.1f}s: '{seg['text'][:60]}'")
    return sorted(list(trans) + missing, key=lambda t: t["start"]) if missing else trans
