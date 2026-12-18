import unittest
from unittest.mock import patch

from core.script_builder import add_missing_speech, create_script


def srt(cues):
    return "\n\n".join(f"{i + 1}\n00:00:{s:02d},000 --> 00:00:{e:02d},000\n{t}" for i, (s, e, t) in enumerate(cues))


class TestCreateScript(unittest.TestCase):
    def test_create_script(self):
        # Two practically continuous lines of the same speaker are merged
        diar = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 4.0}]
        trans = [{"start": 0.5, "end": 1.5, "text": "Hello"}, {"start": 1.6, "end": 3.5, "text": "World"}]

        script = create_script(diar, trans)

        # Merged result: the pause is only 0.1 s
        self.assertEqual(len(script), 1)
        self.assertEqual(script[0]["text_en"], "Hello World")
        self.assertEqual(script[0]["speaker"], "SPEAKER_01")
        self.assertEqual(script[0]["start"], 0.5)
        self.assertEqual(script[0]["end"], 3.5)

    def test_create_script_does_not_merge_across_a_pause(self):
        # A 0.5 s pause stays split: speaking over it drifts out of sync with the original
        diar = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 4.0}]
        trans = [{"start": 0.5, "end": 2.0, "text": "Hello there."}, {"start": 2.5, "end": 4.0, "text": "World again."}]

        script = create_script(diar, trans)

        self.assertEqual([s["text_en"] for s in script], ["Hello there.", "World again."])

    def test_create_script_joins_a_sentence_split_by_whisper(self):
        # The first part does not end a sentence: translating halves separately loses or duplicates content
        diar = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 9.0}]
        trans = [
            {"start": 0.0, "end": 3.0, "text": "His best defense is going to be a good"},
            {"start": 3.8, "end": 4.6, "text": "offense."},
            {"start": 5.5, "end": 8.0, "text": "That is a very destructive bot."},
        ]

        script = create_script(diar, trans)

        self.assertEqual(
            [s["text_en"] for s in script],
            ["His best defense is going to be a good offense.", "That is a very destructive bot."],
        )
        self.assertEqual((script[0]["start"], script[0]["end"]), (0.0, 4.6))

    def test_create_script_never_joins_sentences_of_different_speakers(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 3.0}, {"speaker": "B", "start": 3.0, "end": 6.0}]
        trans = [{"start": 0.0, "end": 2.5, "text": "So what do you"}, {"start": 3.2, "end": 5.5, "text": "think about it?"}]

        script = create_script(diar, trans)

        self.assertEqual(len(script), 2)

    def test_create_script_clamps_a_line_stretched_over_music(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 30.0}]
        trans = [{"start": 3.0, "end": 28.0, "text": "Ready for battle."}]

        script = create_script(diar, trans)

        self.assertLess(script[0]["end"] - script[0]["start"], 5.0)
        self.assertEqual(script[0]["start"], 3.0)

    def test_create_script_clamps_a_short_sentence_stretched_over_fight_noise(self):
        # 13 syllables over 9.7 s: the dub would otherwise be expanded with padding to fill the slot
        diar = [{"speaker": "A", "start": 0.0, "end": 12.0}]
        trans = [{"start": 1.0, "end": 10.7, "text": "This bot of this match does some serious damage."}]

        script = create_script(diar, trans)

        self.assertLess(script[0]["end"] - script[0]["start"], 6.0)

    def test_create_script_does_not_merge_beyond_the_duration_cap(self):
        # Back-to-back lines are still left separate when the block would get too long to stay in sync
        diar = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 16.0}]
        trans = [{"start": 0.0, "end": 9.0, "text": "First long part"}, {"start": 9.1, "end": 15.0, "text": "Second part"}]

        script = create_script(diar, trans)

        self.assertEqual(len(script), 2)

    def test_create_script_merges_a_very_short_line_into_the_previous_one(self):
        # A 0.4 s slot can only hold a clipped fragment, so it is spoken together with the previous line
        diar = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 10.0}]
        trans = [
            {"start": 0.0, "end": 3.0, "text": "First line"},
            {"start": 4.0, "end": 4.4, "text": "O!"},
        ]

        script = create_script(diar, trans)

        self.assertEqual(len(script), 1)
        self.assertEqual(script[0]["text_en"], "First line O!")
        self.assertEqual(script[0]["end"], 4.4)

    def test_create_script_merges_a_short_first_line_forward(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 10.0}]
        trans = [{"start": 0.0, "end": 0.4, "text": "O!"}, {"start": 1.0, "end": 4.0, "text": "Real line"}]

        script = create_script(diar, trans)

        self.assertEqual(len(script), 1)
        self.assertEqual(script[0]["text_en"], "O! Real line")
        self.assertEqual(script[0]["start"], 0.0)

    def test_create_script_different_speakers(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 2.0}, {"speaker": "B", "start": 2.0, "end": 4.0}]
        trans = [{"start": 0.5, "end": 1.5, "text": "Hello"}, {"start": 2.5, "end": 3.5, "text": "World"}]
        script = create_script(diar, trans)
        self.assertEqual(len(script), 2)
        self.assertEqual(script[0]["speaker"], "A")
        self.assertEqual(script[1]["speaker"], "B")

    def test_create_script_dominant_speaker(self):
        # Segment touches A briefly but is mostly spoken by B
        diar = [{"speaker": "A", "start": 0.0, "end": 1.2}, {"speaker": "B", "start": 1.2, "end": 5.0}]
        trans = [{"start": 1.0, "end": 4.0, "text": "Mostly B"}]
        script = create_script(diar, trans)
        self.assertEqual(script[0]["speaker"], "B")

    def test_create_script_no_overlap(self):
        diar = [{"speaker": "A", "start": 10.0, "end": 12.0}]
        trans = [{"start": 0.0, "end": 1.0, "text": "Nobody"}]
        script = create_script(diar, trans)
        self.assertEqual(script[0]["speaker"], "unknown")

    def test_create_script_slack_after(self):
        diar = [
            {"speaker": "A", "start": 0.0, "end": 2.0},
            {"speaker": "B", "start": 2.0, "end": 7.55},
            {"speaker": "A", "start": 7.55, "end": 20.0},
        ]
        trans = [
            {"start": 0.0, "end": 3.0, "text": "This is line number one."},  # 1.0s gap to the next line -> 0.85s slack
            {"start": 4.0, "end": 6.0, "text": "This is line two."},  # 4.0s gap -> capped at 1s
            {"start": 10.0, "end": 12.0, "text": "This is line three."},  # 0.5s gap -> 0.35s slack
            {"start": 12.5, "end": 14.5, "text": "This is line four."},  # last segment -> capped
        ]
        with patch("core.script_builder.SLACK_AFTER_MAX", 1.0), patch("core.script_builder.SLACK_GUARD", 0.15):
            script = create_script(diar, trans)
        self.assertEqual(len(script), 4)
        self.assertAlmostEqual(script[0]["max_end"], 3.85)
        self.assertAlmostEqual(script[1]["max_end"], 7.0)
        self.assertAlmostEqual(script[2]["max_end"], 12.35)
        self.assertAlmostEqual(script[3]["max_end"], 15.5)


class TestPauseBeforeLine(unittest.TestCase):
    def test_script_records_the_silence_before_each_line(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 3.0}, {"speaker": "B", "start": 3.0, "end": 9.0}]
        trans = [
            {"start": 1.0, "end": 3.0, "text": "This is the first line."},
            {"start": 3.3, "end": 5.0, "text": "This is the second one."},
            {"start": 7.0, "end": 9.0, "text": "And this is the third."},
        ]
        with patch("core.script_builder.SLACK_BEFORE_MAX", 0.5), patch("core.script_builder.SLACK_GUARD", 0.15):
            script = create_script(diar, trans)
        self.assertAlmostEqual(script[0]["min_start"], 0.5)
        self.assertAlmostEqual(script[1]["min_start"], 3.15)  # only 0.3 s pause, minus the guard
        self.assertAlmostEqual(script[2]["min_start"], 6.5)


class TestMissingSpeech(unittest.TestCase):
    def test_missing_speech_joins_the_transcription(self):
        cues = [(i * 4, i * 4 + 2, f"Line {i}.") for i in range(12)] + [(50, 53, "Unheard words.")]
        trans = [{"start": i * 4.0, "end": i * 4.0 + 2.0, "text": f"Line {i}."} for i in range(12)]
        out = add_missing_speech(trans, srt(cues))
        self.assertEqual(out[-1]["text"], "Unheard words.")
        self.assertEqual(len(out), 13)
        self.assertEqual(add_missing_speech(trans, ""), trans)

    def test_missing_speech_needs_somebody_speaking(self):
        cues = [(i * 4, i * 4 + 2, f"Line {i}.") for i in range(12)] + [(50, 53, "Unheard words."), (55, 58, "A sign.")]
        trans = [{"start": i * 4.0, "end": i * 4.0 + 2.0, "text": f"Line {i}."} for i in range(12)]
        diar = [{"start": 50.0, "end": 53.0, "speaker": "A"}]
        out = add_missing_speech(trans, srt(cues), diar)
        self.assertEqual([t["text"] for t in out[12:]], ["Unheard words."])
