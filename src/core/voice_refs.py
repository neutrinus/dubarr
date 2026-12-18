"""Stage 4: voice reference clips per speaker (Spec 001, 2.4).

Every line of a speaker is scored (ASR confidence, length, position, clarity, calm), the best ones are cut from the
vocals, checked for noise (ZCR) and kept as ``ref_<speaker>[_<class>][_<n>].wav`` with their text next to them. The
voice audition (Spec 002, 2.3) ranks them later.
"""

import logging
import os
import re
import shutil
from typing import Dict, Optional

from config import EMOTION_REFS, REF_AUDITION_CANDIDATES, REF_MIN_CLARITY_DB
from core import script_check
from core.audio import calm_bonus, clarity_db, voice_level
from core.series_memory import CLIP_BEST_SECONDS, clip_quality
from infrastructure.tts_client import write_ref_text
from utils import measure_zcr, run_cmd

logger = logging.getLogger(__name__)

# A short reference clip grows with the same speaker's lines across pauses up to this long (Spec 001, 2.4)
CLIP_JOIN_GAP = 0.6

# Voice reference candidates per speaker that are cut and checked for noise (ZCR), best scored first
REF_CANDIDATES = 8


def ref_file_name(spk: str, cls: str, n: int) -> str:
    """ref_SPEAKER_03.wav, ref_SPEAKER_03_2.wav (calm); ref_SPEAKER_03_shout.wav, ref_SPEAKER_03_shout_2.wav, ..."""
    tag = "" if cls == "calm" else f"_{cls}"
    return f"ref_{spk}{tag}.wav" if n == 1 else f"ref_{spk}{tag}_{n}.wav"


def ref_file_energy(path: str) -> Optional[str]:
    """The energy class in a Stage 4 clip's name (kept in the name, so a cached Stage 4 still knows it)."""
    name = os.path.basename(path or "")
    if not name.startswith("ref_"):
        return None
    for cls in ("lively", "shout"):
        if re.search(rf"_{cls}(_\d+)?\.wav$", name):
            return cls
    return "calm"


def clarity_bonus(vocals_path, segment, spk) -> int:
    """Score for how clearly the voice stands out from the rest of the mix (Spec 001, 2.4)."""
    clarity = clarity_db(vocals_path, segment["start"], segment["end"])
    if clarity is None:
        return 0
    if clarity < REF_MIN_CLARITY_DB:
        logger.debug(f"Speaker {spk}: {segment['start']:.1f}s is noisy as a reference ({clarity:.1f} dB)")
        return -40
    return 15 if clarity >= 12 else 5 if clarity >= 6 else 0


def apply_calm_scores(scored, vocals_path, spk):
    """Shouted lines lose points against the speaker's own median level over the whole episode (Spec 001, 2.4)."""
    levels = [voice_level(vocals_path, s["start"], s["end"]) for s, _ in scored]
    known = sorted(lv for lv in levels if lv is not None)
    if len(known) < 3:  # too few lines to know the speaker's usual level
        return scored
    median = known[len(known) // 2] if len(known) % 2 else (known[len(known) // 2 - 1] + known[len(known) // 2]) / 2
    out = []
    for (s, total), level in zip(scored, levels):
        bonus = calm_bonus(level, median)
        if bonus < 0:
            logger.debug(f"Speaker {spk}: {s['start']:.1f}s is shouted ({level - median:+.1f} dB), {bonus} points")
        out.append((s, total + bonus))
    return out


def energy_groups(scored):
    """[(energy class, scored candidates)]: one group per class with EMOTION_REFS (Spec 001, 2.4 step 3)."""
    if not EMOTION_REFS:
        return [("calm", scored)]
    groups: Dict[str, list] = {}
    for seg, score in scored:
        groups.setdefault(seg.get("energy") or "calm", []).append((seg, score))
    return [(cls, groups[cls]) for cls in script_check.ENERGY_CLASSES if cls in groups]


def extend_short_clip(seg, script, vocals_path):
    """A candidate under 6 s grows with the same speaker's adjacent lines, up to 10 s (Spec 001, 2.4).

    OmniVoice clones best from 4-10 s, and encoding a reference costs it ~300 MB of VRAM per second of audio
    (Spec 002, 2.3), so a very short clip is grown to 6 s and nothing goes past 10. Only lines right next to it
    (a pause of at most CLIP_JOIN_GAP) of the same speaker that are clean enough as references join, so the clip
    stays one calm stretch of one voice.
    """
    lo, hi = CLIP_BEST_SECONDS
    if seg["end"] - seg["start"] >= lo or seg not in script:
        return seg
    i = j = script.index(seg)

    def usable(other, start, end):
        if other["speaker"] != seg["speaker"] or end - start > hi:
            return False
        clarity = clarity_db(vocals_path, other["start"], other["end"])
        return clarity is None or clarity >= REF_MIN_CLARITY_DB

    start, end = seg["start"], seg["end"]
    while end - start < lo:
        nxt = script[j + 1] if j + 1 < len(script) else None
        prv = script[i - 1] if i > 0 else None
        if nxt and nxt["start"] - end <= CLIP_JOIN_GAP and usable(nxt, start, nxt["end"]):
            j, end = j + 1, nxt["end"]
        elif prv and start - prv["end"] <= CLIP_JOIN_GAP and usable(prv, prv["start"], end):
            i, start = i - 1, prv["start"]
        else:
            break
    if (i, j) == (script.index(seg),) * 2:
        return seg
    text = " ".join(script[k]["text_en"].strip() for k in range(i, j + 1))
    return dict(seg, start=start, end=end, text_en=text)


class VoiceRefExtractor:
    """Cuts the reference clips into ``temp_dir`` (copies into ``<debug_dir>/refs`` when given).

    ``refs`` (speaker -> clips, best first) is what ``extract`` returns, so a cached Stage 4 has it; ``quality``
    (clip -> quality for the voice bank) is only known after a run.
    """

    def __init__(self, temp_dir: str, debug_dir: Optional[str] = None):
        self.temp_dir = temp_dir
        self.debug_dir = debug_dir
        self.refs: Dict[str, list] = {}
        self.quality: Dict[str, float] = {}

    def pick_clean_clips(self, spk, top, vocals_path, count=1, allow_noisy=True):
        """Cuts the best scored candidates and returns up to ``count`` that pass the ZCR check as [(segment, score, wav)].

        When none passes, the least noisy one is returned: the speaker's own voice beats another speaker's reference.
        """
        picked = []
        least_noisy = None  # (zcr, cand, score, wav)
        for cand, score in top:
            tmp_wav = os.path.join(self.temp_dir, f"test_{spk}_{cand['start']}.wav")
            filt = "highpass=f=100,afftdn=nf=-20,speechnorm=e=10:r=0.0001:l=1"
            cmd = ["ffmpeg", "-i", vocals_path, "-ss", str(cand["start"]), "-t", str(cand["end"] - cand["start"])]
            run_cmd(cmd + ["-af", filt, "-ac", "1", "-ar", "24000", tmp_wav, "-y"], "zcr check")

            zcr = measure_zcr(tmp_wav)
            if zcr <= 0.15:
                picked.append((cand, score, tmp_wav))
                if len(picked) >= count:
                    break
                continue
            if not picked and (least_noisy is None or zcr < least_noisy[0]):
                if least_noisy and os.path.exists(least_noisy[3]):
                    os.remove(least_noisy[3])
                least_noisy = (zcr, cand, score, tmp_wav)
            elif os.path.exists(tmp_wav):
                os.remove(tmp_wav)

        if least_noisy and os.path.exists(least_noisy[3]):
            if picked or not allow_noisy:
                os.remove(least_noisy[3])
            else:
                logger.warning(
                    f"Speaker {spk}: no clip passed the ZCR check, using the least noisy one (ZCR {least_noisy[0]:.2f})."
                )
                return [least_noisy[1:]]
        return picked

    def extract(self, script, vocals_path):  # noqa: C901 - one pass over speakers and classes
        logger.info("Extracting Smart Weighted Normalized voice references (v2 - Scored 0-100)")
        self.refs = {}
        self.quality = {}
        ref_debug = os.path.join(self.debug_dir, "refs") if self.debug_dir else None
        if ref_debug:
            os.makedirs(ref_debug, exist_ok=True)

        bad_markers = ["[", "]", "(", ")", "music", "laughter", "scream", "explosion", "sound", "noise", "intro", "theme"]
        total_dur = script[-1]["end"] if script else 0

        best_per_speaker = {}
        all_speakers = set(s["speaker"] for s in script if s["speaker"] != "unknown")

        for spk in all_speakers:
            candidates = [s for s in script if s["speaker"] == spk]
            scored_candidates = []

            for s in candidates:
                txt = s["text_en"].lower()
                if any(x in txt for x in bad_markers):
                    continue
                dur = s["end"] - s["start"]
                if dur < 2.0 or dur > 20.0:
                    continue

                clarity_score = 50
                conf = s.get("avg_logprob", -0.5)
                if conf < -0.4:
                    clarity_score -= 10
                if conf < -0.7:
                    clarity_score -= 15

                nsp = s.get("no_speech_prob", 0)
                if nsp > 0.1:
                    clarity_score -= 10
                if nsp > 0.3:
                    clarity_score -= 20

                cr = s.get("compression_ratio", 1.2)
                if cr > 1.8:
                    clarity_score = 0
                if cr < 0.6:
                    clarity_score -= 10

                words = len(s["text_en"].split())
                wps = words / dur
                if wps < 0.5 or wps > 4.5:
                    clarity_score -= 15

                if clarity_score < 0:
                    clarity_score = 0

                # OmniVoice's tokenizer needs ~300 MB of VRAM per second of reference audio, and the model clones best
                # from 4-10 s (Spec 002, 2.3): short clips come first, anything over REF_MAX_SECONDS is cut anyway
                dur_score = 0
                if 4.0 <= dur <= 8.0:
                    dur_score = 40
                elif 8.0 < dur <= 10.0:
                    dur_score = 30
                elif 3.0 <= dur < 4.0:
                    dur_score = 20
                elif 10.0 < dur <= 14.0:
                    dur_score = 10
                else:
                    dur_score = 0

                pos_score = 0
                if total_dur > 0:
                    rel_pos = s["start"] / total_dur
                    if 0.15 < rel_pos < 0.85:
                        pos_score = 10
                    elif 0.05 < rel_pos < 0.95:
                        pos_score = 5

                total = clarity_score + dur_score + pos_score + clarity_bonus(vocals_path, s, spk)
                scored_candidates.append((s, total))

            if scored_candidates:
                clips = []
                for cls, group in energy_groups(scored_candidates):
                    if cls == "calm":
                        group = apply_calm_scores(group, vocals_path, spk)
                    top = sorted(group, key=lambda x: x[1], reverse=True)[:REF_CANDIDATES]
                    top = [(extend_short_clip(seg, script, vocals_path), score) for seg, score in top]
                    # Only the calm class falls back to a noisy clip: an empty shout class is better than a noisy one
                    picked = self.pick_clean_clips(spk, top, vocals_path, REF_AUDITION_CANDIDATES, allow_noisy=cls == "calm")
                    clips += [(seg, score, wav, cls) for seg, score, wav in picked]
                if not clips and EMOTION_REFS:
                    # No clean clip in any class: the least noisy one of all, like before the classes
                    top = sorted(scored_candidates, key=lambda x: x[1], reverse=True)[:REF_CANDIDATES]
                    top = [(extend_short_clip(seg, script, vocals_path), score) for seg, score in top]
                    picked = self.pick_clean_clips(spk, top, vocals_path, 1)
                    clips = [(seg, score, wav, seg.get("energy") or "calm") for seg, score, wav in picked]

                if clips:
                    paths = []
                    seen: Dict[str, int] = {}
                    used_wavs = set()
                    for seg, score, wav_path, cls in clips:
                        # The same test clip can win in two energy classes (identical start); move it once
                        if wav_path in used_wavs:
                            continue
                        used_wavs.add(wav_path)
                        seen[cls] = seen.get(cls, 0) + 1
                        out = os.path.join(self.temp_dir, ref_file_name(spk, cls, seen[cls]))
                        shutil.move(wav_path, out)
                        write_ref_text(out, seg["text_en"])
                        paths.append(out)
                        clarity = clarity_db(vocals_path, seg["start"], seg["end"])
                        self.quality[out] = clip_quality(seg["end"] - seg["start"], clarity)
                        if ref_debug:
                            shutil.copy(out, os.path.join(ref_debug, os.path.basename(out)[4:]))
                    best_seg, best_score = clips[0][0], clips[0][1]
                    best_per_speaker[spk] = (best_seg, best_score)
                    self.refs[spk] = paths
                    logger.info(
                        f"Speaker {spk} Selected: Score {best_score} (Dur: {best_seg['end'] - best_seg['start']:.1f}s)"
                        + (f", {len(paths)} candidates" if len(paths) > 1 else "")
                    )
                else:
                    logger.warning(f"Speaker {spk}: No clean candidates found after ZCR check.")

        for spk in all_speakers:
            my_best = best_per_speaker.get(spk)
            if not my_best:
                logger.warning(f"  [Speaker {spk}] No candidates found. Voice cloning might fail.")
            elif my_best[1] < 65:
                logger.warning(f"  [Speaker {spk}] Low Score {my_best[1]}. Using best available candidate.")

        return self.refs
