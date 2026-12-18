"""DubbingPipeline: runs the stages of Spec 001 in order for one video.

The stages live in their own modules; this class only wires them together:

- ``workspace``: the task's folder, its debug folder and the step cache (Spec 003)
- ``script_builder``: Stage 2a script from Whisper segments and the diarization
- ``subtitle_sources``: reference and target-language subtitles
- ``speakers``: Stage 2c speaker check, shout/calm merges, energy classes and genders
- ``voice_refs``: Stage 4 reference clips
- ``production``: Stages 5 and 6 (drafts, voice audition, sync pool, mastering, mix)
- ``series_update``: what the episode leaves in the series memory (Spec 006)

What the run learns about the video is kept in one ``EpisodeState``.
"""

import logging
import os
import shutil
import time
from typing import List, Optional

import humanfriendly

from config import VIDEO_FOLDER, TEMP_DIR, METADATA_LOOKUP, METADATA_TIMEOUT, TMDB_API_KEY, MOCK_MODE
from config import TAKE_CHECK, TAKE_VERSIONS, TAKE_VERSIONS_SHORT, TAKE_GOOD_SCORE
from config import GLOSSARY_MODE, ASR_VERIFY, ISO_639_2
from infrastructure.ffmpeg import FFmpegWrapper
from infrastructure.monitor import ResourceMonitor
from core.audio import prep_audio, analyze_audio
from core import audio as audio_processor
from core.episode import EpisodeState
from core.gpu_services import LLMService, TTSService
from core.llm_engine import apply_editor_flags
from core.media_context import lookup_media_info, format_media_context, format_short_context, episode_names
from core.production import ProductionStage
from core.script_builder import (
    add_missing_speech,
    create_script,
    drop_hallucinations,
    drop_unheard_gap_segments,
    script_names,
    trim_repeated_words,
)
from core.series_memory import SeriesMemory, merge_matched_speakers
from core.series_update import glossary_key, remember_series
from core.speakers import SpeakerAnalysis
from core.subtitle_sources import SubtitleSources
from core.subtitles import parse_srt, shift_srt, subtitle_offset
from core.synchronizer import SegmentSynchronizer
from core.take_judge import TakeJudge
from core.voice_refs import VoiceRefExtractor, ref_file_energy
from core.workspace import StepCache, TaskWorkspace

logger = logging.getLogger(__name__)


def lookup_media(vpath):
    """Stage 2b: what this video is (show/episode or movie, synopsis, cast), per METADATA_LOOKUP."""
    if METADATA_LOOKUP == "off":
        return {}
    online = METADATA_LOOKUP == "on" and not MOCK_MODE
    return lookup_media_info(vpath, online=online, tmdb_api_key=TMDB_API_KEY, timeout=METADATA_TIMEOUT)


class DubbingPipeline:
    def __init__(
        self,
        llm_manager,
        tts_manager,
        diar_manager,
        whisper_manager,
        target_langs: List[str],
        db=None,
        output_folder: str = VIDEO_FOLDER,
        temp_dir: str = TEMP_DIR,
        debug_mode: bool = False,
    ):
        self.llm_manager = llm_manager
        self.tts_manager = tts_manager
        self.diar_manager = diar_manager
        self.whisper_manager = whisper_manager
        self.target_langs = target_langs
        self.db = db
        self.output_folder = output_folder
        self.base_temp_dir = temp_dir
        self.debug_mode = debug_mode
        self.workspace = TaskWorkspace(temp_dir, None, debug_mode)
        self.workspace.path = temp_dir  # until a task enters its own workspace
        self.durations = {}
        self.steps = StepCache(db, None, self.durations)
        self.episode = EpisodeState(target_langs=target_langs)
        # Where each dubbed line ended up, per language (read by scripts/e2e_test.py)
        self.placed_segments = {}
        self.abort_event = llm_manager.abort_event
        self.monitor = None
        # The take judge decides on every take and in the voice audition (Spec 002, 2.2 step 4); TAKE_CHECK=off keeps
        # only its signal checks. Whisper only reports its similarity next to it (TAKE_CHECK=whisper, measurement).
        self.take_check = TAKE_CHECK
        self.judge = TakeJudge(temp_dir, signal_only=TAKE_CHECK == "off")
        self.take_checker = getattr(whisper_manager, "transcribe_take", None) if TAKE_CHECK == "whisper" else None
        self.synchronizer = SegmentSynchronizer(
            llm_manager=llm_manager,
            tts_manager=tts_manager,
            temp_dir=temp_dir,
            debug_mode=debug_mode,
            take_checker=self.take_checker,
            judge=self.judge,
            versions=TAKE_VERSIONS,
            short_versions=TAKE_VERSIONS_SHORT,
            good_score=TAKE_GOOD_SCORE,
        )

    @property
    def temp_dir(self) -> str:
        return self.workspace.path

    def _enter_workspace(self, task_id):
        """Gives the task its own folder under TEMP_DIR and points every component that writes files at it."""
        self.workspace = TaskWorkspace(self.base_temp_dir, task_id, self.debug_mode)
        path = self.workspace.enter()
        self.steps = StepCache(self.db, task_id, self.durations)
        self.synchronizer.temp_dir = path
        self.judge.temp_dir = path
        self.tts_manager.temp_dir = path

    def _active_langs(self, vpath) -> List[str]:
        """Target languages the video does not have an audio track in yet."""
        existing = audio_processor.get_audio_languages(vpath)
        active = []
        for lang in self.target_langs:
            if lang.lower() in existing or ISO_639_2.get(lang.lower()) in existing:
                logger.info(f"--- SKIPPING {lang}: Language already exists in source video ---")
            else:
                active.append(lang)
        return active

    def process_video(self, vpath: str, task_id: Optional[int] = None):
        if not os.path.isabs(vpath):
            vpath = os.path.join(VIDEO_FOLDER, vpath)

        logger.info(f"=== PROCESSING FILE: {vpath} (Task: {task_id}) ===")

        # 0. Early check for existing languages
        active_langs = self._active_langs(vpath)
        if not active_langs:
            logger.info("All target languages already exist. Nothing to do.")
            return

        self.target_langs = active_langs
        self.episode = EpisodeState(target_langs=active_langs)
        logger.info(f"Languages to produce: {', '.join(self.target_langs)}")

        start_all = time.perf_counter()
        self._enter_workspace(task_id)
        ddir = self.workspace.reset_debug_dir(self.output_folder, vpath)
        seg_dir = os.path.join(ddir, "segments") if self.debug_mode else None
        if seg_dir and os.path.exists(seg_dir):
            shutil.rmtree(seg_dir)
        if seg_dir:
            os.makedirs(seg_dir, exist_ok=True)

        self.monitor = ResourceMonitor()
        self.monitor.daemon = True
        self.monitor.start()

        a_stereo, vocals = self.steps.run("Stage 1: Audio Separation", prep_audio, vpath, self.temp_dir)
        script = self._build_script(vpath, a_stereo, vocals)
        if script is None:
            return
        tracks = self._produce(script, vocals, a_stereo)
        if tracks:
            self._install(vpath, tracks)
            remember_series(self.episode, script, self.tts_manager)

        self.tts_manager.shutdown()
        if self.monitor:
            self.monitor.stop()
        self.workspace.leave()
        stats = self.llm_manager.llm_stats
        avg_tps = stats["tokens"] / stats["time"] if stats["time"] > 0 else 0
        self._print_report(vpath, time.perf_counter() - start_all, avg_tps)

    def _build_script(self, vpath, a_stereo, vocals):
        """Stages 2-4: the analysed, corrected script with speakers, genders and voice references set up.

        Returns None when the task was aborted.
        """
        ep = self.episode
        analysis_data = self.steps.run(
            "Stage 2: Audio Analysis",
            analyze_audio,
            vocals,
            self.diar_manager,
            self.whisper_manager,
            a_stereo,
            self.temp_dir,
        )
        diar, trans, audio_durs = analysis_data[0], analysis_data[1], analysis_data[2]
        ep.voiceprints = analysis_data[3] if len(analysis_data) > 3 else {}
        self.durations.update(audio_durs)

        # What is this video? (show/episode or movie, synopsis, cast) - context for the analysis and the translator
        media_info = self.steps.run("Stage 2b: Media Metadata", lookup_media, vpath)
        ep.media_info = media_info or {}
        if media_info:
            self.workspace.dump_debug("media_info.json", media_info)

        # Series memory (Spec 006): known persons by voice (merging split speakers), settled name spellings
        ep.series = SeriesMemory.for_media(media_info)
        if ep.series and ep.voiceprints:
            ep.voice_matches = ep.series.match(ep.voiceprints)
            diar, ep.voiceprints, ep.voice_matches = merge_matched_speakers(diar, ep.voiceprints, ep.voice_matches)
        fixed_glossary = ep.series.glossary(glossary_key(ep.target_langs)) if ep.series else {}
        # Settled English phonemes: the TTS input in phonemes mode, what Polish respellings are checked against otherwise
        fixed_phonemes = ep.series.glossary("cmu") if ep.series else {}
        if GLOSSARY_MODE == "phonemes":
            fixed_glossary = {t: t for t in fixed_phonemes}

        subs = SubtitleSources(vpath, ep.target_langs, self.temp_dir)
        speakers = SpeakerAnalysis(ep, self.temp_dir, self.judge, self.whisper_manager)
        source_subs = subs.source()
        if source_subs:
            offset = subtitle_offset(trans, parse_srt(source_subs))
            if offset:
                logger.info(f"Subtitles: shifted by {offset:+.2f}s to the audio (matched by their words)")
                source_subs = shift_srt(source_subs, offset)
        trans = drop_unheard_gap_segments(trans, diar, parse_srt(source_subs) if source_subs else [])
        trans = add_missing_speech(trans, source_subs, diar)
        if ASR_VERIFY:
            names = episode_names(media_info) + list(fixed_glossary or {}) + list(fixed_phonemes or {})
            trans = self.steps.run(
                "Stage 2c: Script Verification",
                speakers.verify_transcript,
                trans,
                diar,
                a_stereo,
                vocals,
                source_subs,
                names,
            )
        script = create_script(diar, trans)
        subs.attach_targets(script)
        self.workspace.dump_debug("script_initial.json", script)
        if self.abort_event.is_set():
            return None

        ref_subs = subs.reference_text(source_subs)
        media_text = format_media_context(media_info)
        hints = ep.series.hints(ep.voice_matches) if ep.series else ""
        sdh_hints = subs.speaker_label_hints(script)
        if sdh_hints:
            hints = f"{hints}\n{sdh_hints}".strip()
        if hints:
            media_text = f"{media_text}\n{hints}".strip()
        analysis_results = self.steps.run(
            "Stage 3: Global Analysis",
            self.llm_manager.analyze_script,
            script,
            self.workspace.debug_dir,
            ref_subs,
            media_text,
            fixed_glossary,
            episode_names(media_info) + script_names(script, source_subs),
            fixed_phonemes,
        )
        ep.global_context = analysis_results["context"]
        if media_info:
            ep.global_context["media"] = format_short_context(media_info)
        ep.speaker_info = analysis_results["speakers"]
        for spk, gender in (ep.series.settled_genders(ep.voice_matches) if ep.series else {}).items():
            ep.speaker_info.setdefault(spk, {})["gender"] = gender
        # analyze_script corrects the script in place; on a cached run only its returned fixes carry them over
        for idx_str, text in analysis_results.get("script_fixes", {}).items():
            if 0 <= int(idx_str) < len(script):
                script[int(idx_str)]["text_en"] = text
        apply_editor_flags(
            script,
            analysis_results.get("script_flags") or {},
            analysis_results.get("speaker_doubts") or {},
            analysis_results.get("script_fixes") or {},
        )
        script = drop_hallucinations(script)
        trim_repeated_words(script)
        speakers.settle_energy(script, vocals)

        extractor = VoiceRefExtractor(self.temp_dir, self.workspace.debug_dir if self.debug_mode else None)
        refs = self.steps.run("Stage 4: Transcription Correction", extractor.extract, script, vocals)
        ep.ref_quality = extractor.quality
        self._setup_voices(refs or {}, script, vocals, speakers)
        return script

    def _setup_voices(self, refs, script, vocals, speakers: SpeakerAnalysis):
        """Reference clips (this episode's and the voice bank's), genders and energy classes go to the TTS."""
        ep = self.episode
        ep.speaker_refs = {spk: list(paths) for spk, paths in refs.items()}
        # A known person's clips from earlier episodes join the candidates; the voice audition ranks them all
        for spk, pid in ep.voice_matches.items():
            bank = [p for p in ep.series.clips(pid) if p not in ep.speaker_refs.get(spk, [])]
            if bank:
                ep.speaker_refs.setdefault(spk, []).extend(bank)
                logger.info(f"Series memory: {spk} gets {len(bank)} reference clips of {pid} from earlier episodes")
        speakers.check_genders(refs, script, vocals)
        genders = {spk: (info or {}).get("gender", "") for spk, info in (ep.speaker_info or {}).items()}
        ep.ref_energy = {p: ref_file_energy(p) for paths in ep.speaker_refs.values() for p in paths if ref_file_energy(p)}
        for pid in set(ep.voice_matches.values()):
            ep.ref_energy.update(ep.series.clip_energies(pid))
        self.tts_manager.set_speaker_refs(ep.speaker_refs, genders, ep.ref_energy)
        self.tts_manager.phonemes = ep.global_context.get("phonemes") or {}

    def _production_stage(self) -> ProductionStage:
        return ProductionStage(
            episode=self.episode,
            workspace=self.workspace,
            steps=self.steps,
            llm_manager=self.llm_manager,
            tts_manager=self.tts_manager,
            whisper_manager=self.whisper_manager,
            synchronizer=self.synchronizer,
            judge=self.judge,
            take_check=self.take_check,
            abort_event=self.abort_event,
            monitor=self.monitor,
            debug_mode=self.debug_mode,
        )

    def _produce(self, script, vocals, a_stereo):
        """Stages 5-6 with the GPU services running: the mixed tracks as [(wav, lang, title)]."""
        # 1 worker for LLM to ensure absolute stability with llama-cpp-python CUDA
        llm_service = LLMService(num_workers=1)
        tts_service = TTSService()
        llm_service.start()
        tts_service.start()
        stage = self._production_stage()
        try:
            # Connect services to monitor for queue size logging
            if self.monitor:
                self.monitor.llm_service = llm_service
                self.monitor.tts_service = tts_service
            self.llm_manager.service = llm_service
            self.tts_manager.service = tts_service
            return stage.run(script, vocals, a_stereo)
        finally:
            self.placed_segments = stage.placed_segments
            # Stop services and unload LLM from VRAM
            llm_service.stop()
            tts_service.stop()
            self.llm_manager.shutdown()
            self.llm_manager.service = None
            self.tts_manager.service = None

    def _install(self, vpath, tracks):
        """Stage 7: muxes the tracks and swaps the result in for the source; the original stays as ``.bak``."""
        ext = os.path.splitext(vpath)[1] or ".mkv"
        final_video = os.path.join(self.temp_dir, f"final_muxed{ext}")
        self.steps.run("Stage 7: Muxing", FFmpegWrapper.mux_video, vpath, tracks, final_video)

        bak_path = vpath + ".bak"
        logger.info(f"Moving original to backup: {bak_path}")
        shutil.move(vpath, bak_path)
        try:
            logger.info(f"Installing dubbed version: {vpath}")
            shutil.move(final_video, vpath)
        except Exception as e:
            logger.error(f"Failed to install dubbed version! Restoring backup. Error: {e}")
            shutil.move(bak_path, vpath)
            raise e

    def _print_report(self, f, t, avg_tps):
        rep = ["\n" + "=" * 50, f" PROFILING REPORT: {f}", "=" * 50]
        for k, v in sorted(self.durations.items()):
            rep.append(f" - {k:35} : {humanfriendly.format_timespan(v)}")
        rep.extend(
            [
                "-" * 50,
                f" - LLM PERFORMANCE                  : {avg_tps:.2f} tokens/s",
                "-" * 50,
                f" TOTAL PROCESSING TIME: {humanfriendly.format_timespan(t)}",
                "=" * 50 + "\n",
            ]
        )
        logger.info("\n".join(rep))
