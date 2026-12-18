import unittest
from unittest.mock import patch

from core.episode import EpisodeState
from core.speakers import SpeakerAnalysis


class TestCheckGenders(unittest.TestCase):
    def test_pitch_never_changes_the_gender(self):
        # MythBusters: Jamie, Alton and Tory measured 220-237 Hz and spoke feminine Polish ("Próbowałam")
        episode = EpisodeState(target_langs=["pl"], speaker_info={"SPEAKER_05": {"name": "Alton Brown", "gender": "male"}})
        with (
            patch("core.speakers.MOCK_MODE", False),
            patch("core.speakers.speaker_pitch", return_value=225.0),
        ):
            SpeakerAnalysis(episode, "/tmp").check_genders({"SPEAKER_05": ["a.wav"]})
        self.assertEqual(episode.speaker_info["SPEAKER_05"], {"name": "Alton Brown", "gender": "male"})

    def test_grammar_gender_beats_the_analysis(self):
        episode = EpisodeState(target_langs=["pl"], speaker_info={"SPEAKER_01": {"name": "Uhura", "gender": "female"}})
        script = [{"speaker": "SPEAKER_01", "subtitles": {"pl": t}} for t in ("Byłem tam.", "Zrobiłem to.", "Widziałem go.")]
        with (
            patch("core.speakers.MOCK_MODE", False),
            patch("core.speakers.speaker_pitch", return_value=240.0),
        ):
            SpeakerAnalysis(episode, "/tmp").check_genders({"SPEAKER_01": ["a.wav"]}, script)
        info = episode.speaker_info["SPEAKER_01"]
        self.assertEqual((info["gender"], info["gender_measured"], info["name"]), ("male", True, ""))


if __name__ == "__main__":
    unittest.main()
