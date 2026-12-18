"""Stages 5 and 6 (Spec 001, 2.5-2.6; Spec 002): drafts and terms per language, designed voices and the voice
audition, the global pool of (line, language) jobs through the sync loop with a checkpoint, then placement,
mastering and the mix of each language's track."""

import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import AUDITION_LINE_REF_MIN, JUDGE_MIN_TEXT, LANG_MAP, MOCK_MODE, TRANSLATION_REVIEW, VOICE_DESIGN
from core import audio as audio_processor
from core.audio import mix_audio
from core.episode import EpisodeState
from core.report import report_rows, summary as report_summary, write_report
from core.voice_audition import audition_voices, design_voices
from core.workspace import StepCache, TaskWorkspace
from utils import count_syllables

logger = logging.getLogger(__name__)


class ProductionStage:
    """One task's Stage 5 and 6. ``run`` returns the mixed tracks as [(wav, lang, title)]."""

    def __init__(
        self,
        episode: EpisodeState,
        workspace: TaskWorkspace,
        steps: StepCache,
        llm_manager,
        tts_manager,
        whisper_manager,
        synchronizer,
        judge,
        take_check: str,
        abort_event,
        monitor=None,
        debug_mode: bool = False,
    ):
        self.episode = episode
        self.workspace = workspace
        self.temp_dir = workspace.path
        self.steps = steps
        self.durations = steps.durations
        self.llm_manager = llm_manager
        self.tts_manager = tts_manager
        self.whisper_manager = whisper_manager
        self.synchronizer = synchronizer
        self.judge = judge
        self.take_check = take_check
        self.abort_event = abort_event
        self.monitor = monitor
        self.debug_mode = debug_mode
        # Where each dubbed line ended up, per language: {"index", "orig_start", "orig_end", "start", "end"}
        self.placed_segments = {}
        self.available_pans = [-0.10, 0.10, -0.03, 0.03, -0.17, 0.17]
        self.speaker_pans = {}

    def run(self, script, vocals, a_stereo):
        """Unified concurrent production for all languages."""
        # 1. Draft Translation for ALL languages (sequential prep)
        all_drafts_by_lang = {}
        for lang in self.episode.target_langs:
            logger.info(f"--- PREPARING DRAFTS FOR LANGUAGE: {lang} ---")
            self.prepare_terms(script, lang)
            t_start_draft = time.perf_counter()
            draft_segments = self.llm_manager.generate_drafts(
                script, lang, self.episode.speaker_info, self.episode.global_context
            )
            if TRANSLATION_REVIEW:
                draft_segments = self.llm_manager.review_drafts(
                    draft_segments, lang, self.episode.speaker_info, self.episode.global_context
                )
            # The sync loop shows neighbouring translations to the refinement
            for seg in draft_segments:
                script[seg["index"]].setdefault("translations", {})[lang] = seg.get("text", "")
            if self.debug_mode:
                with open(os.path.join(self.workspace.debug_dir, f"drafts_{lang}.json"), "w") as f_dbg:
                    json.dump(draft_segments, f_dbg, indent=2, ensure_ascii=False)
            self.durations[f"Stage 5a: Draft Translation ({lang})"] = time.perf_counter() - t_start_draft
            all_drafts_by_lang[lang] = draft_segments

        # 2. Flatten all segments into a single task pool
        all_sync_tasks = []
        for lang, drafts in all_drafts_by_lang.items():
            for seg in drafts:
                all_sync_tasks.append((seg, lang))

        logger.info(f"--- STARTING GLOBAL PRODUCTION POOL ({len(all_sync_tasks)} tasks) ---")
        t_start_sync_all = time.perf_counter()

        sync_results_by_lang = {lang: [] for lang in self.episode.target_langs}
        checkpoint_path = self.workspace.checkpoint_path

        self.load_checkpoint(checkpoint_path, sync_results_by_lang)

        if self.monitor:
            self.monitor.orchestrator_queue_size = len(all_sync_tasks)

        # 3. Global Concurrent Execution (Flattened)
        try:
            self.audition_voices(all_drafts_by_lang)
            self.run_concurrent_sync(all_sync_tasks, sync_results_by_lang, vocals, script, checkpoint_path)
        finally:
            if hasattr(self.whisper_manager, "shutdown_take_check"):
                self.whisper_manager.shutdown_take_check()
            self.judge.shutdown()

        # Per-line report: a summary in the log, the whole table in the debug folder (Spec 001, 2.5)
        for lang in self.episode.target_langs:
            try:
                if self.debug_mode:
                    summary = write_report(
                        os.path.join(self.workspace.debug_dir, f"report_{lang}.tsv"),
                        script,
                        sync_results_by_lang[lang],
                        self.episode.ref_energy,
                    )
                else:
                    summary = report_summary(report_rows(script, sync_results_by_lang[lang]))
                logger.info(f"Production report ({lang}): {summary}")
            except Exception as e:
                logger.warning(f"Production report ({lang}) failed: {e}")

        # Without any dubbed line the "dubbed" track would only be the ducked original, so fail the task instead
        silent_langs = [lang for lang, drafts in all_drafts_by_lang.items() if drafts and not sync_results_by_lang[lang]]
        if silent_langs:
            raise RuntimeError(f"No segment could be synthesized for: {', '.join(silent_langs)}")

        # A track where most lines are silent (typically VRAM exhaustion during synthesis) is worse than no
        # track: fail the task and keep the checkpoint, instead of muxing a broken dub over the original.
        mostly_silent = []
        for lang in self.episode.target_langs:
            results = sync_results_by_lang[lang]
            failed = sum(1 for r in results if r.get("status") == "FAILED_FALLBACK")
            if results and failed * 2 > len(results):
                mostly_silent.append(f"{lang} ({failed}/{len(results)} lines)")
        if mostly_silent:
            raise RuntimeError(f"Too many segment synthesis failures: {', '.join(mostly_silent)}")

        # 4. Mastering & Mixing (Per Language)
        all_audio_tracks = self.finalize_all_languages(sync_results_by_lang, a_stereo, t_start_sync_all)

        self.steps.save("Stage 5: Production", {"langs": self.episode.target_langs})

        # Remove checkpoint upon success
        if os.path.exists(checkpoint_path):
            try:
                os.remove(checkpoint_path)
            except Exception:
                pass

        return all_audio_tracks

    def prepare_terms(self, script, lang):
        """The series' terms and forms of address for this language, with those of the episode's own subtitles on
        top (Spec 006, 5), into global_context["terms"][lang] and ["address"][lang]."""
        stored_terms, stored_address = self.episode.series.terms(lang) if self.episode.series else ({}, {})
        episode = {"terms": {}, "address": {}}
        if any((s.get("subtitles") or {}).get(lang) for s in script):
            try:
                episode = (
                    self.steps.run(
                        f"Stage 5a: Subtitle Terms ({lang})",
                        self.llm_manager.extract_terms,
                        script,
                        lang,
                        self.episode.speaker_info,
                    )
                    or episode
                )
            except Exception as e:
                logger.warning(f"Subtitle terms ({lang}) failed: {e}")
        self.episode.episode_terms[lang] = episode
        self.episode.global_context.setdefault("terms", {})[lang] = {**stored_terms, **(episode.get("terms") or {})}
        self.episode.global_context.setdefault("address", {})[lang] = {**stored_address, **(episode.get("address") or {})}
        if self.episode.global_context["terms"][lang]:
            logger.info(
                f"Terms ({lang}): {len(self.episode.global_context['terms'][lang])} ({len(stored_terms)} from the series)"
            )

    def audition_voices(self, all_drafts_by_lang):
        """Ranks each speaker's reference candidates by how intelligibly they clone (Spec 002, 2.3)."""
        if MOCK_MODE or not self.episode.target_langs:
            return
        lang = self.episode.target_langs[0]
        t0 = time.perf_counter()
        if VOICE_DESIGN:
            try:
                design_voices(
                    self.tts_manager, self.episode.speaker_info, all_drafts_by_lang.get(lang) or [], lang, self.temp_dir
                )
            except Exception as e:
                logger.warning(f"Voice design failed: {e}")
        if self.take_check == "off":
            return
        try:
            scores = audition_voices(
                self.tts_manager,
                self.audition_score,
                all_drafts_by_lang.get(lang) or [],
                lang,
                self.temp_dir,
                self.synchronizer.is_swallowed,
                self.abort_event,
            )
        except Exception as e:
            logger.warning(f"Voice audition failed, keeping the Stage 4 order: {e}")
            return
        self.tts_manager.apply_audition(scores, AUDITION_LINE_REF_MIN)
        if self.tts_manager.line_refs_off:
            logger.info(f"Voice audition: no line clips for {', '.join(sorted(self.tts_manager.line_refs_off))}")
        self.durations["Stage 5a: Voice Audition"] = time.perf_counter() - t0

    def audition_score(self, path, text, lang, ref):
        """The judge's score of an audition take; Whisper's similarity stands in when the judge has no text check."""
        verdict = self.judge.judge(text, path, lang, ref)
        score = verdict["score"]
        if verdict.get("text_match") is None and not verdict.get("problem"):
            check = self.synchronizer._intelligibility(text, path, lang) if count_syllables(text, lang) >= 4 else None
            if check is not None:
                score = min(score, check[0])
                if check[0] < JUDGE_MIN_TEXT:
                    verdict["problem"] = f"UNINTELLIGIBLE (Whisper similarity {check[0]:.2f}, heard '{check[1][:40]}')"
        if verdict.get("problem"):
            logger.info(f"Voice audition: {os.path.basename(ref or '')}: {verdict['problem']}")
        return score

    def load_checkpoint(self, checkpoint_path, sync_results_by_lang):
        """Loads partial results from disk if available."""
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, "r") as f_cp:
                    checkpoint_data = json.load(f_cp)
                    for lang, results in checkpoint_data.items():
                        if lang in sync_results_by_lang:
                            sync_results_by_lang[lang] = results
                logger.info(f"Restored {sum(len(r) for r in sync_results_by_lang.values())} segments from checkpoint.")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")

    def run_concurrent_sync(self, all_sync_tasks, sync_results_by_lang, vocals, script, checkpoint_path):
        """Executes the concurrent synchronization loop with checkpointing."""
        remaining_tasks = []
        for seg, lang in all_sync_tasks:
            idx = seg["index"]
            if any(r["index"] == idx for r in sync_results_by_lang[lang]):
                continue
            remaining_tasks.append((seg, lang))

        logger.info(f"Tasks remaining after checkpoint: {len(remaining_tasks)}/{len(all_sync_tasks)}")
        if not remaining_tasks:
            return

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_task = {
                executor.submit(
                    self.synchronizer.process_segment, task[0], task[1], vocals, script, self.episode.global_context
                ): task
                for task in remaining_tasks
            }

            completed_count = len(all_sync_tasks) - len(remaining_tasks)
            total_tasks = len(all_sync_tasks)
            pending_ids = {seg["index"] for seg, _ in remaining_tasks}

            try:
                for future in as_completed(future_to_task):
                    if self.abort_event.is_set():
                        executor.shutdown(wait=False)
                        raise RuntimeError("Processing aborted via event")

                    seg, lang = future_to_task[future]
                    idx = seg["index"]

                    try:
                        seg_result = future.result(timeout=120)
                        if seg_result:
                            # Restore metadata for mixing
                            seg_result["start"] = script[idx]["start"]
                            seg_result["end"] = script[idx]["end"]
                            seg_result["max_end"] = script[idx].get("max_end", script[idx]["end"])
                            seg_result["min_start"] = script[idx].get("min_start", script[idx]["start"])
                            seg_result["speaker"] = script[idx]["speaker"]
                            seg_result["index"] = idx
                            sync_results_by_lang[lang].append(seg_result)

                            # Update checkpoint every segment
                            try:
                                with open(checkpoint_path, "w") as f_cp:
                                    json.dump(sync_results_by_lang, f_cp, indent=2)
                            except Exception:
                                pass
                    except TimeoutError:
                        logger.error(f"Segment {idx} ({lang}) TIMED OUT in orchestrator. Skipping.")
                    except Exception as e:
                        logger.error(f"Segment {idx} ({lang}) failed completely: {e}")

                    completed_count += 1
                    if idx in pending_ids:
                        pending_ids.remove(idx)

                    if self.monitor:
                        self.monitor.orchestrator_queue_size = total_tasks - completed_count

                    if completed_count % 5 == 0:
                        logger.info(
                            f"  [Global Progress] {completed_count}/{total_tasks} segments processed. Pending IDs sample: {list(pending_ids)[:5]}..."
                        )
            except Exception as e:
                logger.error(f"Orchestrator loop error: {e}")
                raise

    @staticmethod
    def place_take(item, dur, last_end_time):
        """Where a take starts in the mix and how much it is sped up (Spec 002, 2.4).

        A take that would run past its latest end starts earlier, into the silence before the line (down to
        ``min_start``); it never starts before the previous dubbed line has ended.
        """
        start = item["start"]
        max_end = item.get("max_end", item["end"])
        min_start = min(item.get("min_start", start), start)
        overrun = dur - (max_end - start)
        if overrun > 0:
            start -= min(overrun, start - min_start)
        if start < last_end_time and last_end_time - start > 0.05:
            start = last_end_time
        available = max(max_end - start, 0.3)
        speed_factor = 1.0
        if dur > available + 0.2:
            speed_factor = min(dur / available, 1.20)
        return start, speed_factor

    def apply_mastering_and_speed(self, r, f, spk, speed):
        p = self.speaker_pans.get(spk)
        if p is None:
            info = self.episode.speaker_info.get(spk, {})
            name = info.get("name", "").lower()
            desc = info.get("desc", "").lower()
            is_narrator = any(x in name or x in desc for x in ["narrator", "lektor", "narratorka"])
            if is_narrator:
                p = 0.0
                logger.info(f"Speaker {spk} identified as Narrator. Centering audio.")
            else:
                p = self.available_pans.pop(0) if self.available_pans else 0.0
            self.speaker_pans[spk] = p
        info = self.episode.speaker_info.get(spk, {})
        is_narrator = any(
            x in info.get("name", "").lower() or x in info.get("desc", "").lower()
            for x in ["narrator", "lektor", "narratorka"]
        )
        echo = "aecho=0.8:0.9:10:0.2," if not is_narrator else ""
        filt = f"highpass=f=60,{echo}speechnorm=e=4:r=0.0001:l=1,pan=stereo|c0={1.0 - max(0, p):.2f}*c0|c1={1.0 + min(0, p):.2f}*c0,atempo={speed}"
        subprocess.run(["ffmpeg", "-i", r, "-af", filt, f, "-y"], capture_output=True)

    def finalize_all_languages(self, sync_results_by_lang, a_stereo, t_start_sync_all):
        """Processes mastered segments and performs final language mixing."""
        all_audio_tracks = []
        for lang in self.episode.target_langs:
            logger.info(f"--- FINALIZING LANGUAGE: {lang} ---")
            res = sync_results_by_lang[lang]
            res.sort(key=lambda x: x["index"])

            final_audio_segments = []
            self.placed_segments[lang] = []
            last_end_time = 0

            for item in res:
                dur = item["duration"]
                path = item.get("audio_path")
                if not path:
                    # DROPPED: every take was gibberish, the original stays audible (Spec 002, 2.2 step 8)
                    continue
                start, speed_factor = self.place_take(item, dur, last_end_time)

                final_path = os.path.join(self.temp_dir, f"final_{lang}_{item['index']}.wav")
                audio_processor.trim_and_pad_silence(path, dur)

                self.apply_mastering_and_speed(path, final_path, item["speaker"], speed_factor)
                final_audio_segments.append((final_path, start, dur / speed_factor))
                self.placed_segments[lang].append(
                    {
                        "index": item["index"],
                        "orig_start": item["start"],
                        "orig_end": item["end"],
                        "start": start,
                        "end": start + dur / speed_factor,
                    }
                )
                last_end_time = start + (dur / speed_factor)

            final_a = os.path.join(self.temp_dir, f"final_{lang}.wav")
            mix_audio(a_stereo, final_audio_segments, final_a, self.temp_dir)
            self.durations[f"Stage 5b: Sync Production ({lang})"] = (time.perf_counter() - t_start_sync_all) / len(
                self.episode.target_langs
            )
            self.durations[f"Stage 6: Final Mix ({lang})"] = 0.1
            all_audio_tracks.append((final_a, lang, LANG_MAP.get(lang, lang)))
        return all_audio_tracks
