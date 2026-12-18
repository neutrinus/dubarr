"""The subtitles of one video (Spec 001, 2.3): reference subtitles in the source language, cues in the target
languages and SDH speaker labels, from sidecar files or embedded streams."""

import logging
import os
from typing import List, Optional

from core.subtitles import align, find_sidecar, label_hints, lang_codes, parse_srt, read_text, speaker_labels
from infrastructure.ffmpeg import FFmpegWrapper
from utils import clean_srt, run_cmd

logger = logging.getLogger(__name__)


class SubtitleSources:
    def __init__(self, vpath: str, target_langs: List[str], temp_dir: str):
        self.vpath = vpath
        self.target_langs = target_langs
        self.temp_dir = temp_dir

    def find_source_sidecar(self) -> Optional[str]:
        """Picks a sidecar .srt in the source language: `<video>.srt`, `<video>.en.srt`, `<video>.en.hi.srt`, ...

        Subtitles in a target language and forced (partial) subtitles are skipped; English and full ones are preferred.
        """
        return find_sidecar(self.vpath, exclude=self.target_langs)

    def embedded(self, langs=None, exclude=()) -> str:
        """The first embedded subtitle stream tagged with one of ``langs`` (None: any not tagged ``exclude``), as SRT."""
        try:
            meta = FFmpegWrapper.get_metadata(self.vpath)
        except Exception as e:
            logger.warning(f"Failed to read the subtitle streams: {e}")
            return ""
        wanted = set().union(*(lang_codes(x) for x in langs)) if langs else None
        excluded = set().union(*(lang_codes(x) for x in exclude)) if exclude else set()
        subs = [st for st in meta.get("streams", []) if st.get("codec_type") == "subtitle"]
        for n, stream in enumerate(subs):
            tag = str((stream.get("tags") or {}).get("language", "")).lower()
            if (wanted is not None and tag not in wanted) or (wanted is None and tag in excluded):
                continue
            if (stream.get("disposition") or {}).get("forced"):
                continue
            out = os.path.join(self.temp_dir, f"extracted_{tag or 'und'}_{n}.srt")
            try:
                run_cmd(["ffmpeg", "-i", self.vpath, "-map", f"0:s:{n}", out, "-y"], "extract subtitles")
                if os.path.exists(out):
                    return read_text(out)
            except Exception as e:
                logger.warning(f"Failed to extract embedded subtitles: {e}")
        return ""

    def source(self) -> str:
        """The reference subtitles (Spec 001, 2.3) as SRT text: a sidecar in a source language, else embedded."""
        srt_path = self.find_source_sidecar()
        content = ""
        if srt_path:
            logger.info(f"Found external subtitles: {srt_path}")
            try:
                content = read_text(srt_path)
            except Exception as e:
                logger.warning(f"Failed to read external SRT: {e}")
        if not content:
            content = self.embedded(exclude=self.target_langs)
            if content:
                logger.info("Found embedded subtitles.")
        return content

    def reference_text(self, content: Optional[str] = None):
        """The reference subtitles as plain text for the analysis and the transcript corrector."""
        content = self.source() if content is None else content
        if content:
            cleaned = clean_srt(content)
            logger.info(f"Loaded reference subtitles ({len(cleaned)} chars)")
            return cleaned
        logger.info("No reference subtitles found.")
        return ""

    def target_cues(self, lang) -> List:
        """Cues of the subtitles in a target language (Spec 001, 2.3): `<video>.pl.srt`, else an embedded stream."""
        path = find_sidecar(self.vpath, langs=[lang])
        content = ""
        if path:
            try:
                content = read_text(path)
                logger.info(f"Found {lang} subtitles: {path}")
            except Exception as e:
                logger.warning(f"Failed to read {path}: {e}")
        if not content:
            content = self.embedded(langs=[lang])
            if content:
                logger.info(f"Found embedded {lang} subtitles.")
        return parse_srt(content)

    def speaker_label_hints(self, script) -> str:
        """SDH speaker labels ("KIRK:") of the speakers, for the analysis (Spec 001, 2.3)."""
        path = find_sidecar(self.vpath, exclude=self.target_langs, sdh=True)
        if not path:
            return ""
        try:
            hints = label_hints(speaker_labels(script, parse_srt(read_text(path))))
        except Exception as e:
            logger.warning(f"SDH speaker labels failed: {e}")
            return ""
        if hints:
            logger.info(hints)
        return hints

    def attach_targets(self, script):
        """Each script line gets the target-language cues spoken during it: script[i]["subtitles"][lang]."""
        for lang in self.target_langs:
            cues = self.target_cues(lang)
            if not cues:
                continue
            aligned = align(script, cues)
            for s in script:
                if s["index"] in aligned:
                    s.setdefault("subtitles", {})[lang] = aligned[s["index"]]
            logger.info(f"Subtitles ({lang}): {len(cues)} cues on {len(aligned)} of {len(script)} lines")
