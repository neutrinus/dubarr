import unittest
from unittest.mock import MagicMock, patch

from core.pipeline import DubbingPipeline
from core.production import ProductionStage


def build(mode="judge"):
    with patch("core.pipeline.TAKE_CHECK", mode):
        return DubbingPipeline(MagicMock(), MagicMock(), MagicMock(), MagicMock(), target_langs=["pl"])


class TestVoiceAudition(unittest.TestCase):
    def test_audition_ranks_references_before_production(self):
        pipeline = build("judge")
        scores = {"A": {"a.wav": 0.9}}
        with patch("core.production.MOCK_MODE", False), patch("core.production.audition_voices", return_value=scores) as run:
            pipeline._production_stage().audition_voices({"pl": [{"speaker": "A", "text": "x"}]})
        self.assertEqual(run.call_args.args[3], "pl")
        pipeline.tts_manager.apply_audition.assert_called_once_with(scores, 0.8)

    def test_no_audition_when_the_take_check_is_off(self):
        pipeline = build("off")
        with patch("core.production.MOCK_MODE", False), patch("core.production.audition_voices") as run:
            pipeline._production_stage().audition_voices({"pl": []})
        run.assert_not_called()

    def test_whisper_stands_in_for_a_missing_text_check(self):
        pipeline = build()
        pipeline.judge = MagicMock()
        pipeline.judge.judge.return_value = {"score": 1.0, "problem": None, "voice": None, "text_match": None}
        pipeline.synchronizer = MagicMock()
        pipeline.synchronizer._intelligibility.return_value = (0.1, "Wawianca 5,3,3")
        stage = pipeline._production_stage()
        self.assertEqual(stage.audition_score("a.wav", "Po wielu długich godzinach w warsztacie", "pl", "ref.wav"), 0.1)

        pipeline.judge.judge.return_value = {"score": 0.8, "problem": None, "voice": 0.7, "text_match": 0.8}
        self.assertEqual(stage.audition_score("a.wav", "Po wielu długich godzinach w warsztacie", "pl", "ref.wav"), 0.8)


class TestPlaceTake(unittest.TestCase):
    def test_take_starts_early_only_when_it_would_overrun(self):
        item = {"start": 10.0, "end": 12.0, "max_end": 12.5, "min_start": 9.5}
        self.assertEqual(ProductionStage.place_take(item, 2.3, 0.0), (10.0, 1.0))
        start, speed = ProductionStage.place_take(item, 2.8, 0.0)
        self.assertAlmostEqual(start, 9.7)
        self.assertEqual(speed, 1.0)

    def test_early_start_never_overlaps_the_previous_take(self):
        item = {"start": 10.0, "end": 12.0, "max_end": 12.5, "min_start": 9.5}
        start, speed = ProductionStage.place_take(item, 3.0, 9.9)
        self.assertAlmostEqual(start, 9.9)
        self.assertAlmostEqual(speed, 3.0 / 2.6)  # what does not fit is sped up instead


class TestTerms(unittest.TestCase):
    def test_terms_of_the_series_and_the_episode(self):
        pipeline = build()
        ep = pipeline.episode
        ep.series = MagicMock()
        ep.series.terms.return_value = ({"Starfleet": "Gwiezdna Flota", "phaser": "fazer"}, {"A -> B": "ty"})
        pipeline.llm_manager.extract_terms.return_value = {"terms": {"phaser": "fazer ręczny"}, "address": {}}
        stage = pipeline._production_stage()
        stage.prepare_terms([{"text_en": "Phaser!", "subtitles": {"pl": "Fazer!"}}], "pl")
        self.assertEqual(ep.global_context["terms"]["pl"], {"Starfleet": "Gwiezdna Flota", "phaser": "fazer ręczny"})
        self.assertEqual(ep.global_context["address"]["pl"], {"A -> B": "ty"})
        self.assertEqual(ep.episode_terms["pl"]["terms"], {"phaser": "fazer ręczny"})
        # No subtitles: no LLM request, the series' terms only
        pipeline.llm_manager.extract_terms.reset_mock()
        stage.prepare_terms([{"text_en": "Hi."}], "pl")
        pipeline.llm_manager.extract_terms.assert_not_called()
        self.assertEqual(ep.episode_terms["pl"], {"terms": {}, "address": {}})


if __name__ == "__main__":
    unittest.main()
