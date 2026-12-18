import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from core.workspace import StepCache, TaskWorkspace


class TestTaskWorkspace(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def test_a_finished_task_leaves_no_files(self):
        ws = TaskWorkspace(self.base, 7)
        self.assertEqual(ws.enter(), os.path.join(self.base, "task_7"))
        self.assertTrue(os.path.isdir(ws.path))
        self.assertEqual(ws.checkpoint_path, os.path.join(self.base, "task_7", "stage5_checkpoint_7.json"))
        ws.leave()
        self.assertFalse(os.path.exists(ws.path))
        self.assertTrue(os.path.isdir(self.base))

    def test_kept_in_debug_mode(self):
        ws = TaskWorkspace(self.base, None, debug_mode=True)
        ws.enter()
        ws.leave()
        self.assertTrue(os.path.isdir(os.path.join(self.base, "standalone")))

    def test_debug_dir_is_emptied_and_only_made_in_debug_mode(self):
        with patch("shutil.rmtree") as rm, patch("os.path.exists", return_value=True), patch("os.makedirs") as mk:
            d = TaskWorkspace(self.base).reset_debug_dir("/videos", "test.mp4")
            rm.assert_called_once()
            mk.assert_not_called()
        self.assertEqual(d, os.path.join("/videos", "debug_test"))

    def test_debug_json_only_in_debug_mode(self):
        ws = TaskWorkspace(self.base, debug_mode=True)
        d = ws.reset_debug_dir(self.base, "clip.mkv")
        ws.dump_debug("x.json", {"a": "ł"})
        with open(os.path.join(d, "x.json"), encoding="utf-8") as f:
            self.assertIn("ł", f.read())
        quiet = TaskWorkspace(self.base)
        quiet.reset_debug_dir(self.base, "other.mkv")
        quiet.dump_debug("x.json", {})
        self.assertFalse(os.path.exists(os.path.join(self.base, "debug_other")))


class TestStepCache(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()

    def test_runs_and_caches_without_previous_result(self):
        self.db.get_step_result.return_value = None
        func = MagicMock(return_value={"x": 1})
        steps = StepCache(self.db, 7)
        self.assertEqual(steps.run("Stage X", func, "arg"), {"x": 1})
        func.assert_called_once_with("arg")
        self.db.save_step_result.assert_called_once_with(7, "Stage X", "DONE", result_data={"x": 1})
        self.assertIn("Stage X", steps.durations)

    def test_reuses_cached_result_when_files_exist(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            self.db.get_step_result.return_value = [f.name, "vocals"]
            func = MagicMock()
            self.assertEqual(StepCache(self.db, 7).run("Stage X", func), [f.name, "vocals"])
            func.assert_not_called()

    def test_reruns_when_cached_file_is_missing(self):
        self.db.get_step_result.return_value = ["/nonexistent/orig.wav"]
        func = MagicMock(return_value=["/new/orig.wav"])
        self.assertEqual(StepCache(self.db, 7).run("Stage X", func), ["/new/orig.wav"])
        func.assert_called_once()

    def test_no_cache_without_task_id(self):
        func = MagicMock(return_value=1)
        StepCache(self.db, None).run("Stage X", func)
        self.db.get_step_result.assert_not_called()
        self.db.save_step_result.assert_not_called()


if __name__ == "__main__":
    unittest.main()
