"""Who speaks, and how: Stage 2c speaker check by voiceprint, shout/calm merges and energy classes, and the chain
that decides each speaker's gender (Spec 001, 2.2c and 2.4; Spec 002, 2.3)."""

import logging
from typing import Dict, List, Optional

from config import GENDER_MIN_CONFIDENCE, GENDER_VOICE_CONFIDENCE, REF_AUDITION_CANDIDATES
from config import EMOTION_REFS, MOCK_MODE
from core import script_check
from core.episode import EpisodeState
from core.gender_classifier import GenderClassifier, speaker_clips
from core.media_context import cast_gender
from core.script_builder import dominant_speaker
from core.subtitles import grammar_gender, parse_srt
from core.voice_audition import median_pitch, speaker_pitch

logger = logging.getLogger(__name__)


class SpeakerAnalysis:
    """Works on the speakers of ``episode`` (speaker_info, voiceprints, voice_matches) in place."""

    def __init__(self, episode: EpisodeState, temp_dir: str, judge=None, whisper_manager=None):
        self.episode = episode
        self.temp_dir = temp_dir
        self.judge = judge
        self.whisper_manager = whisper_manager

    def verify_transcript(self, trans, diar, original_path, vocals_path, subtitles, names):
        """Stage 2c (Spec 001, 2.2c): each segment's speaker by its voiceprint, unsure segments heard again."""
        segments = [dict(t, speaker=t.get("speaker") or dominant_speaker(diar, t["start"], t["end"])) for t in trans]
        if MOCK_MODE:
            return segments
        vocals = script_check.load_samples(vocals_path, self.temp_dir)
        segments = script_check.recheck_speakers(segments, self.episode.voiceprints, self.judge.voiceprint_samples, vocals)
        if not any(script_check.is_unsure(t) for t in segments):
            return segments
        original = script_check.load_samples(original_path, self.temp_dir)
        self.whisper_manager.load_model()
        try:
            segments = script_check.second_hearing(
                segments,
                lambda samples, prompt: self.whisper_manager.transcribe_samples(samples, prompt),
                original,
                vocals,
                names,
                parse_srt(subtitles) if subtitles else [],
            )
        finally:
            self.whisper_manager.shutdown()
        return segments

    def settle_energy(self, script, vocals_path):
        """Merges a shouting cluster into the same person's calm one (Spec 002, 2.3), then gives every line its
        energy class (Spec 001, 2.4)."""
        if not EMOTION_REFS or MOCK_MODE or not script:
            return
        samples = script_check.load_samples(vocals_path, self.temp_dir)
        if samples is None:
            return
        measures = script_check.measure_lines(script, samples, median_pitch)
        measured = {
            s: (i or {}).get("gender")
            for s, i in (self.episode.speaker_info or {}).items()
            if (i or {}).get("gender_measured")
        }
        measured.update(self.grammar_genders(script))
        merges = script_check.shout_merges(
            script, measures, self.episode.speaker_info or {}, self.episode.voiceprints or {}, measured
        )
        for loud, calm in merges.items():
            for s in script:
                if s["speaker"] == loud:
                    s["speaker"] = calm
                    s["speaker_moved"] = ",".join(x for x in (s.get("speaker_moved"), loud) if x)
            if self.episode.voiceprints.get(loud):
                self.episode.shout_prints[calm] = self.episode.voiceprints.pop(loud)
            if loud in self.episode.voice_matches:
                self.episode.voice_matches.setdefault(calm, self.episode.voice_matches[loud])
                del self.episode.voice_matches[loud]
            (self.episode.speaker_info or {}).pop(loud, None)
        counts = script_check.assign_energy(script, measures)
        for spk, by_class in sorted(counts.items()):
            logger.info(f"Energy {spk}: " + ", ".join(f"{n} {c}" for c, n in sorted(by_class.items())))

    def grammar_genders(self, script) -> Dict[str, str]:
        """Speaker -> gender told by the first-person forms of its target-language subtitles (Spec 001, 2.3)."""
        out: Dict[str, str] = {}
        if not script:
            return out
        for lang in self.episode.target_langs:
            texts: Dict[str, List[str]] = {}
            for s in script or []:
                sub = (s.get("subtitles") or {}).get(lang)
                if sub:
                    texts.setdefault(s["speaker"], []).append(sub)
            for spk, lines in texts.items():
                gender = grammar_gender(lines, lang)
                if gender and spk not in out:
                    out[spk] = gender
        return out

    def set_measured_gender(self, spk: str, gender: str, why: str):
        info = self.episode.speaker_info.setdefault(spk, {})
        guessed = info.get("gender")
        if guessed != gender:
            logger.info(f"Speaker {spk}: {why}, so {gender} (the analysis said '{guessed}')")
            # The analysis took this speaker for someone else: "Jenny Taft (male)" makes the translator use
            # feminine forms for a man
            if guessed in ("male", "female") and info.get("name"):
                logger.info(f"Speaker {spk}: dropping the name '{info['name']}', which belongs to a {guessed} person")
                info["name"] = ""
        info["gender"] = gender
        info["gender_measured"] = True

    def check_genders(self, refs: Dict[str, List[str]], script=None, vocals: Optional[str] = None):
        """Who tells a speaker's gender, in this order (Spec 002, 2.3): the subtitles' grammar; the voice classifier when
        it is very sure (GENDER_VOICE_CONFIDENCE); the cast list for the speaker's name; the analysis when it names the
        speaker; and the voice classifier again, less sure (GENDER_MIN_CONFIDENCE), for an unnamed or doubted speaker.
        A name the measured gender contradicts is dropped. The pitch is only logged.

        The classifier goes before the cast list because that list is looked up by the name the analysis gave, and the
        analysis swaps names: in MythBusters S2012E19 it named Kari "Jamie Hyneman" and Grant "Kari Byron"; the
        classifier heard all 11 speakers right. The pitch decided before and was wrong in 9 of 11 verdicts, always
        making a man a woman.
        """
        grammar = self.grammar_genders(script)
        # The corrector doubts the name of these speakers ("Chris Rose is referring to himself in the third person"),
        # so their cast entry may belong to someone else
        doubted = {s.get("speaker") for s in (script or []) if s.get("speaker_doubt")}
        series = self.episode.series
        decided = set(grammar) | set(series.settled_genders(self.episode.voice_matches or {}) if series else ())
        for spk, gender in grammar.items():
            self.set_measured_gender(spk, gender, "the subtitles' grammar says so")
        heard = self.classify_voices(refs, script, vocals)
        for spk, (verdict, confidence) in heard.items():
            if spk not in decided and verdict and confidence >= GENDER_VOICE_CONFIDENCE:
                decided.add(spk)
                self.set_measured_gender(spk, verdict, f"the voice classifier is sure ({confidence:.2f})")
        media = self.episode.media_info or {}
        for spk, info in (self.episode.speaker_info or {}).items():
            if spk in decided or spk in doubted or not info.get("name"):
                continue
            cast = cast_gender(media, info.get("name", ""))
            if cast:
                decided.add(spk)
            if cast and cast != info.get("gender"):
                logger.info(
                    f"Speaker {spk}: the cast says '{info['name']}' is {cast} (the analysis said '{info.get('gender')}')"
                )
                info["gender"] = cast
        for spk, (verdict, confidence) in heard.items():
            info = self.episode.speaker_info.setdefault(spk, {})
            name = (info.get("name") or "").strip()
            named = name and name.lower() != "unknown" and spk not in doubted
            if spk in decided or (named and info.get("gender") in ("male", "female")):
                continue
            if verdict and confidence >= GENDER_MIN_CONFIDENCE and verdict != info.get("gender"):
                self.set_measured_gender(
                    spk, verdict, f"nothing else tells the gender, the voice classifier hears it ({confidence:.2f})"
                )

    def classify_voices(self, refs: Dict[str, List[str]], script=None, vocals: Optional[str] = None) -> Dict:
        """{speaker: (verdict, confidence)} of the voice classifier; every verdict is logged with the speaker's pitch."""
        if MOCK_MODE:
            return {}
        classifier = GenderClassifier()
        samples = script_check.load_samples(vocals, self.temp_dir) if classifier.enabled and vocals else None
        heard = {}
        try:
            for spk in sorted(set(refs) | set(self.episode.speaker_info or {})):
                if spk == "unknown":
                    continue
                info = self.episode.speaker_info.setdefault(spk, {})
                pitch = speaker_pitch(list(refs.get(spk) or [])[:REF_AUDITION_CANDIDATES])
                verdict, confidence = classifier.classify(speaker_clips(script or [], samples, spk))
                said = f"{verdict or 'unclear'} ({confidence:.2f})" if confidence else "no verdict"
                logger.info(
                    f"Speaker {spk}: voice classifier {said}, pitch {f'{pitch:.0f} Hz' if pitch else '?'}, "
                    f"gender '{info.get('gender')}'"
                )
                heard[spk] = (verdict, confidence)
        finally:
            classifier.shutdown()
        return heard
