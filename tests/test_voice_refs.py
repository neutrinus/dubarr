import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from core.voice_refs import VoiceRefExtractor, apply_calm_scores, extend_short_clip


class TestExtractRefs(unittest.TestCase):
    def setUp(self):
        self.extractor = VoiceRefExtractor(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.extractor.temp_dir)

    def test_extract_refs_returns_golden_refs(self):
        script = [
            {"speaker": "A", "start": 10.0, "end": 18.0, "text_en": "This is a long and clean line of dialogue here"},
            {"speaker": "A", "start": 20.0, "end": 21.0, "text_en": "Short"},
        ]
        with (
            patch("core.voice_refs.run_cmd"),
            patch("core.voice_refs.measure_zcr", return_value=0.05),
            patch("core.voice_refs.shutil.move"),
        ):
            refs = self.extractor.extract(script, "vocals.wav")

        self.assertEqual(list(refs.keys()), ["A"])
        self.assertEqual(len(refs["A"]), 1)
        self.assertTrue(refs["A"][0].endswith("ref_A.wav"))
        self.assertIs(refs, self.extractor.refs)
        with open(os.path.join(self.extractor.temp_dir, "ref_A.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), script[0]["text_en"])

    def test_extract_refs_prefers_a_clear_line_over_a_noisy_one(self):
        script = [
            {"speaker": "A", "start": 10.0, "end": 18.0, "text_en": "Huge sparks with every hit from the spinner here"},
            {"speaker": "A", "start": 30.0, "end": 38.0, "text_en": "This next battle is going to be beautiful indeed"},
        ]
        clarity = {10.0: 1.0, 30.0: 15.0}  # the first line is shouted over the crowd
        with (
            patch("core.voice_refs.run_cmd"),
            patch("core.voice_refs.measure_zcr", return_value=0.05),
            patch("core.voice_refs.shutil.move"),
            patch("core.voice_refs.clarity_db", side_effect=lambda v, start, end: clarity[start]),
        ):
            self.extractor.extract(script, "vocals.mp3")

        with open(os.path.join(self.extractor.temp_dir, "ref_A.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), script[1]["text_en"])
        # The noisy line stays as a lower candidate for the voice audition
        with open(os.path.join(self.extractor.temp_dir, "ref_A_2.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), script[0]["text_en"])

    def test_extract_refs_keeps_up_to_the_audition_candidates(self):
        script = [
            {"speaker": "A", "start": 10.0 + 10 * n, "end": 18.0 + 10 * n, "text_en": f"Line number {n} of a calm talk here"}
            for n in range(5)
        ]
        with (
            patch("core.voice_refs.run_cmd"),
            patch("core.voice_refs.measure_zcr", return_value=0.05),
            patch("core.voice_refs.shutil.move"),
            patch("core.voice_refs.REF_AUDITION_CANDIDATES", 3),
        ):
            refs = self.extractor.extract(script, "vocals.wav")
        self.assertEqual([os.path.basename(p) for p in refs["A"]], ["ref_A.wav", "ref_A_2.wav", "ref_A_3.wav"])

    def test_extract_refs_keeps_the_speakers_own_voice_when_every_clip_is_noisy(self):
        script = [
            {"speaker": "A", "start": 10.0, "end": 18.0, "text_en": "Huge sparks with every hit from the spinner here"},
            {"speaker": "A", "start": 30.0, "end": 38.0, "text_en": "This next battle is going to be beautiful indeed"},
        ]
        zcr = iter([0.3, 0.2])

        def cut(cmd, label):
            open(cmd[-2], "wb").close()

        with (
            patch("core.voice_refs.run_cmd", side_effect=cut),
            patch("core.voice_refs.measure_zcr", side_effect=lambda path: next(zcr)),
            patch("core.voice_refs.shutil.move") as move,
            patch("core.voice_refs.os.remove"),
        ):
            refs = self.extractor.extract(script, "vocals.mp3")

        self.assertIn("A", refs)
        # The second tested clip had the lower ZCR
        self.assertIn("test_A_30.0", move.call_args.args[0])


class TestCalmReferences(unittest.TestCase):
    def test_shouted_line_loses_to_calm_talk_after_it(self):
        lines = [{"start": float(t), "end": float(t) + 8} for t in (10, 30, 50, 70)]
        # Shouting at 10 s, the calm talk comes later in the episode
        levels = {10.0: -12.0, 30.0: -20.0, 50.0: -21.0, 70.0: -19.0}
        with patch("core.voice_refs.voice_level", side_effect=lambda v, start, end: levels[start]):
            scored = apply_calm_scores([(s, 90) for s in lines], "vocals.wav", "A")
        best = max(scored, key=lambda x: x[1])[0]
        self.assertNotEqual(best["start"], 10.0)
        self.assertLess(dict((s["start"], v) for s, v in scored)[10.0], 90 - 20)

    def test_too_few_lines_leave_scores_alone(self):
        scored = [({"start": 1.0, "end": 5.0}, 50), ({"start": 9.0, "end": 14.0}, 60)]
        with patch("core.voice_refs.voice_level", return_value=-20.0):
            self.assertEqual(apply_calm_scores(scored, "v.wav", "A"), scored)


class TestExtendShortClip(unittest.TestCase):
    def line(self, start, end, spk="A", text="x"):
        return {"start": start, "end": end, "speaker": spk, "text_en": text}

    def test_a_short_clip_grows_with_adjacent_lines_of_the_speaker(self):
        script = [
            self.line(0.0, 2.0, "B"),
            self.line(2.2, 4.0, text="Hello."),
            self.line(4.3, 7.0, text="Calm talk."),
            self.line(7.2, 15.0, text="Too long to join."),
        ]
        with patch("core.voice_refs.clarity_db", return_value=12.0):
            out = extend_short_clip(script[2], script, "v.wav")
        # The next line would make it 10.8 s; the previous one (another speaker before it) fits
        self.assertEqual((out["start"], out["end"], out["text_en"]), (2.2, 7.0, "Hello. Calm talk."))

    def test_noisy_or_distant_neighbours_do_not_join(self):
        script = [self.line(0.0, 2.0), self.line(3.0, 5.0), self.line(5.2, 7.0)]
        with patch("core.voice_refs.clarity_db", return_value=1.0):  # crowd over the voice
            self.assertIs(extend_short_clip(script[1], script, "v.wav"), script[1])
        long_clip = self.line(10.0, 17.0)
        self.assertIs(extend_short_clip(long_clip, [long_clip], "v.wav"), long_clip)
