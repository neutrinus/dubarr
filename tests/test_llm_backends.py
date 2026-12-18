import unittest
from unittest.mock import MagicMock, patch

from core.llm_backends import LlamaCppBackend, LLMUnavailable, ServerBackend, make_backend
from core.llm_engine import LLMManager


class TestMakeBackend(unittest.TestCase):
    def test_server_only_with_an_url_and_never_in_mock_mode(self):
        with patch("core.llm_backends.LLM_API_URL", "http://llama:8080/v1"):
            self.assertIsInstance(make_backend("m.gguf"), ServerBackend)
            self.assertIsInstance(make_backend("m.gguf", mock=True), LlamaCppBackend)
        with patch("core.llm_backends.LLM_API_URL", ""):
            self.assertIsInstance(make_backend("m.gguf"), LlamaCppBackend)

    def test_a_server_holds_no_model(self):
        backend = ServerBackend("http://llama:8080/v1")
        backend.load()
        backend.unload()
        self.assertFalse(backend.holds_model)


class TestLlamaCppBackend(unittest.TestCase):
    def test_without_llama_cpp_the_llm_is_unavailable(self):
        with patch("core.llm_backends.Llama", None):
            with self.assertRaises(LLMUnavailable):
                LlamaCppBackend("m.gguf").load()

    def test_loads_on_the_chosen_gpu_and_unloads(self):
        backend = LlamaCppBackend("/models/m.gguf")
        with (
            patch("core.llm_backends.Llama") as llama,
            patch("core.llm_backends.GPUManager.get_best_gpu", return_value="cuda:1"),
            patch("core.llm_backends.os.path.exists", return_value=True),
        ):
            backend.load()
        self.assertEqual(llama.call_args.kwargs["main_gpu"], 1)
        self.assertTrue(backend.holds_model)
        backend.chat([{"role": "user", "content": "x"}], max_tokens=5)
        llama.return_value.create_chat_completion.assert_called_once_with(
            messages=[{"role": "user", "content": "x"}], max_tokens=5
        )
        backend.unload()
        self.assertFalse(backend.holds_model)
        with self.assertRaises(RuntimeError):
            backend.chat([])


class TestManagerLifecycle(unittest.TestCase):
    def setUp(self):
        patcher = patch("core.llm_engine.MOCK_MODE", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.manager = LLMManager(model_path="m.gguf", inference_lock=None, target_langs=["pl"])
        self.manager.backend = MagicMock(holds_model=False)

    def test_load_failure_aborts_the_task(self):
        self.manager.backend.load.side_effect = RuntimeError("CUDA error")
        self.manager.load_model()
        self.assertEqual(self.manager.status, "ERROR")
        self.assertTrue(self.manager.abort_event.is_set())

    def test_missing_llama_cpp_raises(self):
        self.manager.backend.load.side_effect = LLMUnavailable("no llama_cpp")
        with self.assertRaises(LLMUnavailable):
            self.manager.load_model()
        self.assertEqual(self.manager.status, "ERROR")

    def test_shutdown_unloads_only_a_loaded_model(self):
        self.manager.shutdown()
        self.manager.backend.unload.assert_not_called()
        self.manager.backend.holds_model = True
        self.manager.status = "READY"
        self.manager.shutdown()
        self.manager.backend.unload.assert_called_once()
        self.assertEqual(self.manager.status, "IDLE")


if __name__ == "__main__":
    unittest.main()
