import os
import unittest
from unittest.mock import patch

from gputaskman import llm, stores


class StoresDriveRootAndApiKeyTests(unittest.TestCase):
    def test_windows_drive_root_ollama_and_hf_blobs_keep_separator(self):
        digest = "a" * 64
        with patch.object(stores, "ollama_names", return_value={digest: ["qwen3:8b"]}) as mock_ollama:
            got = stores.store_name(rf"D:\blobs\sha256-{digest}")
        self.assertEqual(got, "qwen3:8b")
        mock_ollama.assert_called_once_with("D:" + os.sep)

        with patch.object(stores, "_hf_weight_blobs", return_value={"abc": "org/repo"}) as mock_hf:
            got = stores.hf_weight_name(r"D:\models--org--repo\blobs\abc")
        self.assertEqual(got, "org/repo")
        mock_hf.assert_called_once_with(os.path.join("D:" + os.sep, "models--org--repo"), "org/repo")

    def test_api_key_accepts_vllm_underscore_flag_spelling(self):
        self.assertEqual(llm.api_key(["vllm", "serve", "org/model", "--api_key", "secret"]), "secret")
        self.assertEqual(llm.api_key(["vllm", "serve", "org/model", "--api_key=secret"]), "secret")
        self.assertEqual(llm.api_key(["llama-server", "--api-key", "secret"]), "secret")
        self.assertEqual(llm.api_key(["llama-server", "--api-key=k1,k2"]), "k1")
        self.assertIsNone(llm.api_key(["vllm", "serve", "org/model", "--api_key_file", "/tmp/k"]))


if __name__ == "__main__":
    unittest.main()
