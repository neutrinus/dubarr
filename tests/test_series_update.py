import unittest
from unittest.mock import MagicMock

from core.episode import EpisodeState
from core.series_update import bank_update, remember_series


class TestRememberSeries(unittest.TestCase):
    def test_saves_the_used_names_and_never_fails(self):
        ep = EpisodeState(target_langs=["pl"], series=MagicMock())
        ep.global_context = {"glossary": {"Razorback": "Rejzorbek", "Ice Wave": "Ajs Łejw"}}
        remember_series(ep, [{"text_en": "Razorback spins up."}], MagicMock())
        ep.series.save_glossary.assert_called_once_with("pl", ep.global_context["glossary"], ["Razorback"], replace=[])

        # The names' English phonemes are kept too, and a settled spelling that failed the check is replaced
        ep.series.reset_mock()
        ep.global_context = {
            "glossary": {"Ice Wave": "Ajs Łejw"},
            "name_phonemes": {"Ice Wave": "AY1 S W EY1 V"},
            "glossary_replaced": ["Ice Wave"],
        }
        remember_series(ep, [{"text_en": "Ice Wave wins."}], MagicMock())
        ep.series.save_glossary.assert_any_call("pl", {"Ice Wave": "Ajs Łejw"}, ["Ice Wave"], replace=["Ice Wave"])
        ep.series.save_glossary.assert_any_call("cmu", {"Ice Wave": "AY1 S W EY1 V"}, ["Ice Wave"])

        ep.series.save_glossary.side_effect = OSError("disk full")
        remember_series(ep, [], MagicMock())  # logged, not raised

    def test_saves_the_terms_of_the_episode(self):
        ep = EpisodeState(target_langs=["pl"], series=MagicMock())
        ep.global_context = {"terms": {"pl": {"Starfleet": "Gwiezdna Flota"}}}
        ep.episode_terms = {"pl": {"terms": {}, "address": {}}}
        remember_series(ep, [{"text_en": "Starfleet calls."}], MagicMock())
        ep.series.save_terms.assert_called_with("pl", {}, {}, ["Starfleet"])

    def test_no_series_no_saving(self):
        remember_series(EpisodeState(target_langs=["pl"]), [{"text_en": "Hi."}], MagicMock())


class TestBankUpdate(unittest.TestCase):
    def test_speakers_with_three_lines_and_their_audited_real_clips(self):
        ep = EpisodeState(target_langs=["pl"])
        ep.voiceprints = {"A": [1.0, 0.0]}
        ep.voice_matches = {"A": "V001"}
        ep.speaker_info = {"A": {"name": "Host", "gender": "male", "desc": "commentator"}}
        ep.ref_energy = {"ref_A.wav": "calm"}
        ep.shout_prints = {"A": [0.0, 1.0]}
        tts = MagicMock()
        tts.speaker_refs = {"A": ["ref_A.wav", "design_A.wav", "ref_A_2.wav"], "B": ["ref_B.wav"]}
        tts.audition = {"ref_A.wav": 0.9, "design_A.wav": 0.95}
        tts.designed = {"design_A.wav"}
        script = [{"speaker": "A"}] * 3 + [{"speaker": "B"}] * 2
        update = bank_update(ep, script, tts)
        self.assertEqual(list(update), ["A"])
        self.assertEqual(update["A"]["clips"], [("ref_A.wav", 0.9, None, "calm")])
        self.assertEqual(update["A"]["shout_print"], [0.0, 1.0])
        self.assertEqual((update["A"]["person"], update["A"]["profile"]["name"]), ("V001", "Host"))


if __name__ == "__main__":
    unittest.main()
