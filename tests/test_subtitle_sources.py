import os
import shutil
import tempfile
import unittest

from core.subtitle_sources import SubtitleSources


def srt(cues):
    return "\n\n".join(f"{i + 1}\n00:00:{s:02d},000 --> 00:00:{e:02d},000\n{t}" for i, (s, e, t) in enumerate(cues))


class TestSubtitleDiscovery(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.video = os.path.join(self.dir, "Show - S07E02 - The Well WEBDL-1080p.mkv")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def touch(self, suffix):
        path = os.path.splitext(self.video)[0] + suffix
        open(path, "w").close()
        return path

    def test_prefers_full_english_over_hearing_impaired_and_skips_target_language(self):
        self.touch(".pl.srt")
        self.touch(".en.forced.srt")
        hi = self.touch(".en.hi.srt")
        self.assertEqual(SubtitleSources(self.video, ["pl"], self.dir).find_source_sidecar(), hi)
        en = self.touch(".en.srt")
        self.assertEqual(SubtitleSources(self.video, ["pl"], self.dir).find_source_sidecar(), en)
        plain = self.touch(".srt")
        self.assertEqual(SubtitleSources(self.video, ["pl"], self.dir).find_source_sidecar(), plain)

    def test_only_target_language_subtitles(self):
        self.touch(".pl.srt")
        self.touch("-thumb.srt")
        self.assertIsNone(SubtitleSources(self.video, ["pl"], self.dir).find_source_sidecar())


class TestTargetSubtitles(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.video = os.path.join(self.dir, "Show - S01E01.mkv")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def write(self, suffix, text):
        with open(os.path.splitext(self.video)[0] + suffix, "w", encoding="utf-8") as f:
            f.write(text)

    def test_target_cues_go_to_the_lines(self):
        self.write(".pl.srt", srt([(1, 3, "Byłem tam."), (5, 6, "Dobrze.")]))
        script = [
            {"index": 0, "start": 0.5, "end": 3.5, "speaker": "A"},
            {"index": 1, "start": 4.0, "end": 7.0, "speaker": "B"},
        ]
        SubtitleSources(self.video, ["pl"], self.dir).attach_targets(script)
        self.assertEqual([s.get("subtitles") for s in script], [{"pl": "Byłem tam."}, {"pl": "Dobrze."}])

    def test_subtitle_credits_are_not_cues(self):
        from core.subtitles import is_credit, parse_srt

        for credit in (
            "MythBusters 11x07 Surreal Gourmet Hour Original air date Nov",
            "Sync and corrections by atrn97g for www.addic7ed.com",
            "Subtitles by explosiveskull",
            "Tłumaczenie: Jan Kowalski",
            "Downloaded from OpenSubtitles",
            "napisy24.pl",
        ):
            self.assertTrue(is_credit(credit), credit)
        for line in (
            "Let's sync the cameras.",
            "The translation is wrong, Spock.",
            "Napisy są złe.",
            "Mr. Spock, report.",
            "I lost 3.5 pounds.",
            "Corrections to the course, Mr. Sulu.",
        ):
            self.assertFalse(is_credit(line), line)
        cues = parse_srt(srt([(1, 3, "Sync and corrections by atrn97g for www.addic7ed.com"), (5, 6, "Hello.")]))
        self.assertEqual([c[2] for c in cues], ["Hello."])


if __name__ == "__main__":
    unittest.main()
