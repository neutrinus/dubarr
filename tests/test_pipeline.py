import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from core.pipeline import DubbingPipeline


class TestDubbingPipeline(unittest.TestCase):
    def setUp(self):
        self.mock_tts = MagicMock()
        self.pipeline = DubbingPipeline(
            llm_manager=MagicMock(),
            tts_manager=self.mock_tts,
            diar_manager=MagicMock(),
            whisper_manager=MagicMock(),
            target_langs=["pl"],
            debug_mode=False,
        )

    def test_each_task_gets_its_own_workspace(self):
        base = tempfile.mkdtemp()
        self.pipeline.base_temp_dir = base

        self.pipeline._enter_workspace(7)
        ws = self.pipeline.temp_dir
        self.assertEqual(ws, os.path.join(base, "task_7"))
        self.assertTrue(os.path.isdir(ws))
        self.assertEqual(self.pipeline.synchronizer.temp_dir, ws)
        self.assertEqual(self.pipeline.judge.temp_dir, ws)
        self.assertEqual(self.mock_tts.temp_dir, ws)
        self.assertEqual(self.pipeline.steps.task_id, 7)
        self.assertEqual(self.pipeline._production_stage().temp_dir, ws)

        self.pipeline.workspace.leave()
        self.assertFalse(os.path.exists(ws))
        self.assertTrue(os.path.isdir(base))
        shutil.rmtree(base)

    def test_workspace_is_kept_in_debug_mode(self):
        base = tempfile.mkdtemp()
        self.pipeline.base_temp_dir = base
        self.pipeline.debug_mode = True

        self.pipeline._enter_workspace(None)
        self.pipeline.workspace.leave()

        self.assertTrue(os.path.isdir(os.path.join(base, "standalone")))
        shutil.rmtree(base)


class TestTakeCheckModes(unittest.TestCase):
    def build(self, mode):
        with patch("core.pipeline.TAKE_CHECK", mode):
            return DubbingPipeline(MagicMock(), MagicMock(), MagicMock(), MagicMock(), target_langs=["pl"])

    def test_take_check_modes(self):
        judge, whisper, off = self.build("judge"), self.build("whisper"), self.build("off")
        self.assertIs(judge.synchronizer.judge, judge.judge)
        self.assertFalse(judge.judge.signal_only)
        self.assertIsNone(judge.synchronizer.take_checker)
        self.assertIsNotNone(whisper.synchronizer.take_checker)
        self.assertTrue(off.judge.signal_only)
        self.assertEqual(off._production_stage().take_check, "off")


class TestTakeCheckMode(unittest.TestCase):
    def test_values(self):
        from config import _take_check_mode

        self.assertEqual(_take_check_mode("judge"), "judge")
        self.assertEqual(_take_check_mode("on"), "judge")
        self.assertEqual(_take_check_mode("Audition"), "judge")
        self.assertEqual(_take_check_mode("whisper"), "whisper")
        self.assertEqual(_take_check_mode("off"), "off")
        self.assertEqual(_take_check_mode("false"), "off")


if __name__ == "__main__":
    unittest.main()
