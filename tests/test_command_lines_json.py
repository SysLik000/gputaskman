"""--json --command-lines: an opt-in, redacted command line per process; everything else stays as it was."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from gputaskman import record
from gputaskman.cli import main
from gputaskman.collector import ProcRow, Snapshot
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail
from gputaskman.report import dump, to_dict, to_json_dict

GiB = 1 << 30
SECRET = "sk-SYNTHETIC-not-a-real-key"
LONG_ARG = "word " * 4000
TAIL = "TAIL-MARKER-END"
COMMAND = ["C:\\tools\\llama-server.exe", "--model", "C:\\models\\m.gguf", "--api-key", SECRET,
           "--api_key=" + SECRET, "--api-key-file=C:\\keys\\secret.txt", "--system-prompt", LONG_ARG, "--tail", TAIL]


def snapshot(command: list[str] | None = None) -> Snapshot:
    def row(pid, name, cmdline, **extra):
        return ProcRow(pid, name, "LLM", ProcGpu(dedicated=GiB), ProcDetail(pid, name, cmdline=cmdline), **extra)

    return Snapshot(taken=1, adapter=None, adapters=[], nv=None, driver="", cuda="",
                    vram_total=16 * GiB, vram_used=4 * GiB, shared_used=0,
                    procs=[row(10, "llama-server.exe", list(command or COMMAND)),
                           row(20, "protected.exe", []),  # command line unreadable
                           row(30, "vmwp.exe", [], host=True, origin="windows")])


def run_cli(*args: str, command: list[str] | None = None) -> tuple[str, str, int]:
    out, err, code = io.StringIO(), io.StringIO(), 0
    with patch("sys.argv", ["gputaskman", *args]), patch("gputaskman.cli.time.sleep"), \
            patch("gputaskman.collector.Collector") as collector, \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        collector.return_value.sample.return_value = snapshot(command)
        try:
            main()
        except SystemExit as stop:
            code = stop.code
    return out.getvalue(), err.getvalue(), code


class CommandLineJsonTests(unittest.TestCase):
    def test_opt_in_shows_the_whole_redacted_command_with_its_tail(self):
        out, _, code = run_cli("--json", "--no-system", "--command-lines")
        self.assertEqual(code, 0)
        shown = json.loads(out)["processes"][0]["command_line"]
        self.assertEqual(len(shown), len(COMMAND))
        self.assertEqual(shown[-2:], ["--tail", TAIL])  # the end of a long command is not cut off
        self.assertEqual(shown[COMMAND.index(LONG_ARG)], LONG_ARG)
        self.assertEqual(shown[:3], COMMAND[:3])
        self.assertEqual(shown[3:7], ["--api-key", "***", "--api_key=***", "--api-key-file=***"])
        self.assertNotIn(SECRET, out)
        self.assertNotIn("secret.txt", out)

    def test_every_value_after_a_multi_value_api_key_is_hidden(self):
        # vLLM's --api-key / --api_key take several space-separated values; --api-key-file takes one path.
        keys = ["KEY-ONE-SYNTHETIC", "KEY-TWO-SYNTHETIC", "KEY-THREE-SYNTHETIC", "UNDER-ONE-SYNTHETIC",
                "UNDER-TWO-SYNTHETIC", "INLINE-SYNTHETIC", "FILE-SYNTHETIC.txt"]
        command = ["vllm", "serve", "my-model", "--api-key", keys[0], keys[1], keys[2], "--port", "8000",
                   "--api_key", keys[3], keys[4], "--served-model-name", "served", "--api-key=" + keys[5], "ordinary",
                   "--api-key-file", keys[6], "after-file", "--system-prompt", LONG_ARG, "--tail", TAIL]
        out, _, code = run_cli("--json", "--no-system", "--command-lines", command=command)
        self.assertEqual(code, 0)
        for key in keys:
            self.assertNotIn(key, out)
        self.assertEqual(json.loads(out)["processes"][0]["command_line"], [
            "vllm", "serve", "my-model", "--api-key", "***", "***", "***", "--port", "8000",
            "--api_key", "***", "***", "--served-model-name", "served", "--api-key=***", "ordinary",
            "--api-key-file", "***", "after-file", "--system-prompt", LONG_ARG, "--tail", TAIL])

    def test_an_unreadable_command_is_null_not_empty(self):
        out, _, _ = run_cli("--json", "--no-system", "--command-lines")
        procs = json.loads(out)["processes"]
        self.assertIn("command_line", procs[1])
        self.assertIsNone(procs[1]["command_line"])
        self.assertIsNone(procs[2]["command_line"])  # a Windows host row has no local command line

    def test_default_json_has_no_command_lines_and_is_otherwise_the_same(self):
        plain, _, _ = run_cli("--json", "--no-system")
        self.assertEqual(json.loads(plain), json.loads(json.dumps(to_dict(snapshot()), default=str)))
        for text in (SECRET, TAIL, "llama-server.exe --", "command_line"):
            self.assertNotIn(text, plain)
        opted, _, _ = run_cli("--json", "--no-system", "--command-lines")
        data = json.loads(opted)
        for proc in data["processes"]:
            proc.pop("command_line")
        self.assertEqual(data, json.loads(plain))

    def test_text_output_and_the_live_view_do_not_take_the_flag(self):
        for args in (["--once", "--command-lines"], ["--command-lines"]):
            with self.subTest(args=args):
                out, err, code = run_cli(*args)
                self.assertEqual(code, 2)
                self.assertIn("--command-lines needs --json", err)
                self.assertEqual(out, "")
        self.assertNotIn(TAIL, dump(snapshot(), False, command_lines=True))

    def test_help_explains_the_privacy_caveat(self):
        out, _, _ = run_cli("--help")
        text = " ".join(out.split())
        self.assertIn("--command-lines", text)
        self.assertIn("other secrets in arguments are not detected", text)

    def test_recordings_never_carry_command_lines(self):
        self.assertNotIn("command_line", json.dumps(to_json_dict(snapshot())))
        self.assertNotIn("command_line", json.dumps(record.make_sample(snapshot)()))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.jsonl")
            err = io.StringIO()
            with patch("sys.argv", ["gputaskman", "record", "-o", path, "--command-lines"]), \
                    contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                main()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("unrecognized arguments", err.getvalue())
            self.assertFalse(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
