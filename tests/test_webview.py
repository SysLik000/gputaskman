"""WebView2 host hints, on synthetic processes. Only the Windows reader test looks at a real one: itself."""

from __future__ import annotations

import dataclasses
import io
import itertools
import json
import os
import sys
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from textual.widgets import DataTable, Static

from gputaskman.app import GpuTaskManager, process_label
from gputaskman.collector import Collector
from gputaskman.dxgi import Adapter
from gputaskman.llm import redact_cmdline
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector
from gputaskman.record import make_sample, run
from gputaskman.report import to_dict, to_text
from gputaskman.webview import (MAX_PARENT_LINKS, ProcessLink, WebViewHost, host_argument, read_process_link,
                                resolve_webview_host)

GiB = 1 << 30
MiB = 1 << 20
RUNTIME = r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application\143.0\msedgewebview2.exe"
SAMPLED = {4100: 412 * MiB, 4200: 154 * MiB, 4300: 86 * MiB}


def webview(pid, *args, created=100.0, exe=RUNTIME):
    return ProcDetail(pid, exe.rsplit("\\", 1)[-1], exe=exe, cmdline=[exe, *args], create_time=created)


def details():
    return {
        4100: webview(4100, "--type=gpu-process", "--webview-exe-name=WhatsApp.exe", "--webview-exe-version=2.3000.1"),
        4200: webview(4200, "--type=gpu-process"),
        4300: webview(4300, "--type=gpu-process"),
    }


def links():
    return {
        4200: ProcessLink("msedgewebview2.exe", 100.0, 4210),
        4210: ProcessLink("msedgewebview2.exe", 90.0, 4220),
        4220: ProcessLink("SearchHost.exe", 80.0, 900),
        4300: ProcessLink("msedgewebview2.exe", 100.0, 4310),
    }


def collector(processes, sizes=None):
    sizes = SAMPLED if sizes is None else sizes
    c = Collector.__new__(Collector)
    c.adapter = Adapter(1, "NVIDIA Test", 0x10DE, 16 * GiB, 0, False)
    c.adapters = [c.adapter]
    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
    c.nvml = Mock(ok=False)
    c.counters = Mock(host_procs={})
    c.counters.sample.side_effect = lambda: (
        {1: {pid: ProcGpu(dedicated=size, shared=0) for pid, size in sizes.items()}},
        {1: AdapterGpu(dedicated=sum(sizes.values()), shared=0)})
    c.inspector = ProcInspector()
    c.inspector._cache = dict(processes)
    c.inspector._ports_time = float("inf")
    c.inspector.needs_scan = Mock(return_value=False)
    c.prober = Mock()
    return c


def with_rows(chain, processes):
    """The chain, plus a link for each sampled process that is not in it: still running, with no parent."""
    return {pid: ProcessLink(d.name, d.create_time, 0) for pid, d in processes.items()} | chain


def sample(c, chain):
    chain = with_rows(chain, c.inspector._cache)
    with ExitStack() as stack:
        stack.enter_context(patch("gputaskman.collector.BACKEND", "wddm"))
        stack.enter_context(patch("gputaskman.procinfo._create_time",
                                  side_effect=lambda pid: c.inspector._cache[pid].create_time))
        reads = stack.enter_context(patch("gputaskman.collector.read_process_link", side_effect=chain.get))
        return c.sample(), [call.args[0] for call in reads.call_args_list]


class HostArgumentTests(unittest.TestCase):
    def test_genuine_token_names_the_host(self):
        for value in ("WhatsApp.exe", "My Notes App.exe", "SEARCHHOST.EXE", "[bold red]x.exe", "Büro.exe"):
            with self.subTest(value=value):
                flag, version = f"--webview-exe-name={value}", "--webview-exe-version=10.0.1"
                self.assertEqual(host_argument([RUNTIME, "--type=gpu-process", flag, version]), value)
                self.assertEqual(host_argument([RUNTIME, version, flag]), value)

    def test_absent_flag_is_not_an_unusable_one(self):
        flag = "--webview-exe-name=Fake.exe"
        for args in ([], ["--type=gpu-process"], [f"--user-data-dir=C:\\x {flag}"], [f"--note={flag}"],
                     ["--webview-exe-name-extra=Fake.exe"], ["--webview-exe-version=1.0"], [f" {flag}"],
                     ["--", flag], ["--api-key", "--", flag],
                     ["--api-key", flag], ["--api_key", flag], [f"--api-key={flag}"]):
            with self.subTest(args=args):
                self.assertIsNone(host_argument([RUNTIME, *args]))
        self.assertIsNone(host_argument([flag]))
        self.assertIsNone(host_argument([]))

    def test_no_masked_or_terminated_token_is_ever_a_host(self):
        flag = "--webview-exe-name=Fake.exe"
        for cmdline in itertools.product([RUNTIME, flag, "--api-key", "--api_key", "--api-key=x", "--"], repeat=4):
            with self.subTest(cmdline=cmdline):
                shown = redact_cmdline(list(cmdline))[1:]
                before_end = shown[:cmdline.index("--", 1) - 1] if "--" in cmdline[1:] else shown
                self.assertEqual(host_argument(list(cmdline)), "Fake.exe" if flag in before_end else None)

    def test_unusable_or_conflicting_values_are_rejected(self):
        for value in ("", " ", ".exe", "WhatsApp", "WhatsApp.exe ", " WhatsApp.exe", "C:\\Apps\\WhatsApp.exe",
                      "../WhatsApp.exe", "C:WhatsApp.exe", "Whats\nApp.exe", "Whats\x1b[31mApp.exe", "\u202eexe.exe",
                      "What?.exe", "msedgewebview2.exe", "MSEdgeWebView2.EXE", "a" * 252 + ".exe"):
            with self.subTest(value=value):
                self.assertEqual(host_argument([RUNTIME, f"--webview-exe-name={value}"]), "")
        self.assertEqual(host_argument([RUNTIME, "--webview-exe-name", "WhatsApp.exe"]), "")
        self.assertEqual(host_argument([RUNTIME, "--webview-exe-name=A.exe", "--webview-exe-name=B.exe"]), "")
        self.assertEqual(host_argument([RUNTIME, "--webview-exe-name=A.exe", "--webview-exe-name="]), "")
        self.assertEqual(host_argument([RUNTIME, "--webview-exe-name=A.exe", "--webview-exe-name=a.EXE"]), "A.exe")
        for pair in (("Fu\u00df.exe", "Fuss.exe"), ("\ufb01le.exe", "file.exe"), ("\u0130.exe", "i\u0307.exe")):
            with self.subTest(pair=pair):
                self.assertEqual(host_argument([RUNTIME, *(f"--webview-exe-name={name}" for name in pair)]), "")


class ResolverTests(unittest.TestCase):
    def resolve(self, d, chain=None):
        reads = Mock(side_effect=with_rows(chain or {}, {d.pid: d}).get)
        return resolve_webview_host(d, reads), [call.args[0] for call in reads.call_args_list]

    def test_only_the_actual_runtime_executable_is_eligible(self):
        flag = "--webview-exe-name=WhatsApp.exe"
        self.assertEqual(self.resolve(webview(1, flag, exe=r"C:\x\MSEdgeWebView2.EXE")),
                         (WebViewHost("WhatsApp.exe", "argument"), [1]))
        for exe in ("", r"C:\x\msedge.exe", r"C:\x\chrome.exe", r"C:\x\Teams.exe", r"C:\x\msedgewebview2.exe.exe",
                    r"C:\x\notmsedgewebview2.exe", r"C:\msedgewebview2.exe\other.exe"):
            with self.subTest(exe=exe):
                named = dataclasses.replace(webview(4200, flag, exe=exe), name="msedgewebview2.exe")
                self.assertEqual(self.resolve(named, links()), (None, []))

    def test_an_unknown_or_conflicting_process_name_gives_no_hint(self):
        for name in ("?", "", "chrome.exe", "m\u017fedgewebview2.exe"):
            with self.subTest(name=name):
                for d in (webview(4200, "--webview-exe-name=Real.exe"), details()[4200]):
                    self.assertEqual(self.resolve(dataclasses.replace(d, name=name), links()), (None, []))
        self.assertEqual(self.resolve(webview(1, "--webview-exe-name=Real.exe", exe="C:\\m\u017fedgewebview2.exe")),
                         (None, []))
        lookalike = webview(1, "--webview-exe-name=Real.exe", exe="C:\\m\u017fedgewebview2.exe")
        self.assertEqual(self.resolve(dataclasses.replace(lookalike, name="msedgewebview2.exe")), (None, []))

    def test_argument_never_needs_the_parent_chain(self):
        usable = webview(4200, "--webview-exe-name=WhatsApp.exe")
        conflicting = webview(4200, "--webview-exe-name=A.exe", "--webview-exe-name=B.exe")
        self.assertEqual(self.resolve(usable), (WebViewHost("WhatsApp.exe", "argument"), [4200]))
        self.assertEqual(self.resolve(conflicting, links()), (None, []))

    def test_a_reported_host_needs_the_same_running_process(self):
        d = webview(4200, "--webview-exe-name=WhatsApp.exe")
        for name, link in {"exited or denied": None, "reused": ProcessLink("msedgewebview2.exe", 100.003, 0),
                           "other image": ProcessLink("other.exe", 100.0, 0)}.items():
            with self.subTest(name):
                self.assertEqual(self.resolve(d, {4200: link}), (None, [4200]))

    def test_first_other_ancestor_is_the_host(self):
        self.assertEqual(self.resolve(details()[4200], links()),
                         (WebViewHost("SearchHost.exe", "ancestor"), [4200, 4210, 4220]))

    def test_unread_arguments_or_start_time_give_no_hint(self):
        d = details()[4200]
        self.assertEqual(self.resolve(dataclasses.replace(d, cmdline=[]), links()), (None, []))
        self.assertEqual(self.resolve(dataclasses.replace(d, create_time=0.0), links()), (None, []))
        flagged = dataclasses.replace(details()[4100], create_time=0.0)
        self.assertEqual(self.resolve(flagged), (None, []))

    def test_broker_shell_or_system_ancestor_ends_the_search(self):
        for name in (
                "ApplicationFrameHost.exe", "backgroundTaskHost.exe", "browser_broker.exe", "cmd.exe", "conhost.exe",
                "CredentialUIBroker.exe", "cscript.exe", "csrss.exe", "ctfmon.exe", "dllhost.exe", "explorer.exe",
                "Explorer.EXE", "lsass.exe", "MicrosoftEdgeUpdate.exe", "OpenConsole.exe", "powershell.exe", "pwsh.exe",
                "rundll32.exe", "RuntimeBroker.exe", "services.exe", "sihost.exe", "smss.exe", "svchost.exe",
                "SystemSettingsBroker.exe", "taskhostw.exe", "unsecapp.exe", "userinit.exe", "UserOOBEBroker.exe",
                "WindowsTerminal.exe", "wininit.exe", "winlogon.exe", "WmiPrvSE.exe", "wscript.exe", "wt.exe",
                "System", "MemCompression", "", "bad\x07.exe"):
            with self.subTest(name=name):
                chain = links() | {4220: ProcessLink(name, 80.0, 900), 900: ProcessLink("WhatsApp.exe", 70.0, 800)}
                self.assertEqual(self.resolve(details()[4200], chain), (None, [4200, 4210, 4220]))

    def test_windows_apps_that_can_show_web_content_are_not_suppressed(self):
        for name in ("SystemSettings.exe", "ShellExperienceHost.exe", "StartMenuExperienceHost.exe",
                     "TextInputHost.exe", "ShellHost.exe"):
            with self.subTest(name=name):
                chain = links() | {4220: ProcessLink(name, 80.0, 900)}
                self.assertEqual(self.resolve(details()[4200], chain)[0], WebViewHost(name, "ancestor"))

    def test_untrustworthy_links_give_no_hint(self):
        base = links()
        cases = {
            "own process gone": {4200: None},
            "own PID reused": {4200: ProcessLink("msedgewebview2.exe", 100.003, 4210)},
            "own PID was someone else's": {4200: ProcessLink("msedgewebview2.exe", 99.997, 4210)},
            "own image changed": {4200: ProcessLink("other.exe", 100.0, 4210)},
            "parent exited or denied": {4210: None},
            "host exited or denied": {4220: None},
            "parent newer than child": {4210: ProcessLink("msedgewebview2.exe", 100.003, 4220)},
            "host newer than parent": {4220: ProcessLink("SearchHost.exe", 90.003, 900)},
            "parent start unknown": {4210: ProcessLink("msedgewebview2.exe", 0.0, 4220)},
            "host start unknown": {4220: ProcessLink("SearchHost.exe", 0.0, 900)},
            "self reference": {4200: ProcessLink("msedgewebview2.exe", 100.0, 4200)},
            "cycle": {4210: ProcessLink("msedgewebview2.exe", 90.0, 4200)},
            "no parent": {4210: ProcessLink("msedgewebview2.exe", 90.0, 0), 0: ProcessLink("Idle.exe", 1.0, 0)},
            "system parent": {4210: ProcessLink("msedgewebview2.exe", 90.0, 4), 4: ProcessLink("System.exe", 1.0, 0)},
        }
        for name, change in cases.items():
            with self.subTest(name):
                host, reads = self.resolve(details()[4200], base | change)
                self.assertIsNone(host)
                self.assertEqual(len(reads), len(set(reads)))

    def test_parent_links_are_capped(self):
        def chain(runtimes):
            found = {4200 + i: ProcessLink("msedgewebview2.exe", 100.0 - i, 4201 + i) for i in range(runtimes)}
            return found | {4200 + runtimes: ProcessLink("SearchHost.exe", 50.0, 900)}

        host, reads = self.resolve(details()[4200], chain(MAX_PARENT_LINKS))
        self.assertEqual((host, len(reads)), (WebViewHost("SearchHost.exe", "ancestor"), 5))
        host, reads = self.resolve(details()[4200], chain(MAX_PARENT_LINKS + 1))
        self.assertEqual((host, len(reads)), (None, 5))


class ReusedProcess:
    """PID 4100 as psutil and the link reader see it, handed to a new owner after ``replaced_after`` looks."""

    def __init__(self, replaced_after, replacement=r"C:\llama\llama-server.exe", during_read=False):
        self.replaced_after, self.replacement, self.during_read = replaced_after, replacement, during_read
        self.looks = self.opened = self.links = 0
        self.taken, self.hosts, self.probed = 1000.0, [], []

    def owner(self):
        if self.looks > self.replaced_after:
            return self.taken + 0.004, self.replacement, [self.replacement, "--webview-exe-name=NewHost.exe"]
        return self.taken - 1, RUNTIME, [RUNTIME, "--webview-exe-name=OldHost.exe"]

    def open(self, pid):
        self.looks, self.opened = self.looks + 1, self.opened + 1
        created, exe, _ = self.owner()

        def cmdline():
            self.looks += self.during_read
            return self.owner()[2]

        return SimpleNamespace(pid=pid, create_time=lambda: created, exe=lambda: exe, cmdline=cmdline,
                               name=lambda: exe.rsplit("\\", 1)[-1], parent=lambda: None)

    def link(self, pid):
        self.looks, self.links = self.looks + 1, self.links + 1
        created, exe, _ = self.owner()
        return ProcessLink(exe.rsplit("\\", 1)[-1], created, 0)

    def record_two_samples(self, test):
        c = collector({}, {4100: 412 * MiB})
        c.inspector._ports = {4100: [11434]}
        c.prober.get.return_value = c.prober.locked_port.return_value = None
        lines = []
        for patcher in (patch("gputaskman.collector.BACKEND", "wddm"), patch("psutil.Process", self.open),
                        patch("gputaskman.collector.read_process_link", self.link)):
            test.enterContext(patcher)
        for _ in range(2):
            c.prober.reset_mock()
            snap = c.sample()
            self.hosts.append(snap.procs[0].webview_host)
            self.probed.append([call.args[0] for call in c.prober.get.call_args_list if call.args[0]])
            out = io.StringIO()
            run(make_sample(lambda: snap), out, interval=1, duration=0.5, clock=iter([0.0] + [1.0] * 20).__next__,
                sleep=lambda _: None)
            test.assertNotIn("webview", out.getvalue().replace("msedgewebview2.exe", ""))
            lines.append(json.loads(out.getvalue().splitlines()[0])["processes"][0])
        return lines


class CollectionTests(unittest.TestCase):
    def test_hints_sit_beside_unchanged_rows_and_exports(self):
        c = collector(details())
        snap, reads = sample(c, links())
        with patch("gputaskman.collector.resolve_webview_host", return_value=None):
            plain, _ = sample(c, links())
        plain.taken = snap.taken
        self.assertEqual({r.pid: r.webview_host for r in snap.procs}, {
            4100: WebViewHost("WhatsApp.exe", "argument"), 4200: WebViewHost("SearchHost.exe", "ancestor"), 4300: None})
        self.assertEqual({(r.name, r.kind) for r in snap.procs}, {("msedgewebview2.exe", "browser")})
        self.assertEqual({r.pid: r.gpu.dedicated for r in snap.procs}, SAMPLED)
        self.assertEqual(snap.attributed, sum(SAMPLED.values()))
        self.assertEqual(sorted(reads), [4100, 4200, 4210, 4220, 4300, 4310])
        self.assertEqual(to_text(snap), to_text(plain))
        self.assertEqual(json.dumps(to_dict(snap)), json.dumps(to_dict(plain)))

    def test_siblings_share_one_lookup_per_sample_and_nothing_is_kept(self):
        processes = {pid: webview(pid, "--type=renderer") for pid in (4200, 4201)}
        chain = links() | {4201: ProcessLink("msedgewebview2.exe", 100.0, 4210)}
        c = collector(processes, dict.fromkeys(processes, 64 * MiB))
        snap, reads = sample(c, chain)
        self.assertEqual([r.webview_host.name for r in snap.procs], ["SearchHost.exe"] * 2)
        self.assertEqual(sorted(reads), [4200, 4201, 4210, 4220])
        snap, reads = sample(c, {})
        self.assertEqual([r.webview_host for r in snap.procs], [None, None])
        self.assertEqual(sorted(reads), [4200, 4201])

    def test_reused_pid_never_keeps_the_old_hint(self):
        c = collector(details())
        self.assertEqual(sample(c, links())[0].procs[0].webview_host.name, "WhatsApp.exe")
        with patch("gputaskman.collector.BACKEND", "wddm"), \
                patch("gputaskman.collector.read_process_link", return_value=None), \
                patch("gputaskman.procinfo._create_time", return_value=200.0), \
                patch.object(ProcInspector, "_new", side_effect=lambda pid: webview(pid, created=200.0)):
            snap = c.sample()
        self.assertEqual([r.webview_host for r in snap.procs], [None] * 3)

    def test_a_pid_reused_after_its_details_were_read_loses_only_the_hint(self):
        process = ReusedProcess(replaced_after=1)
        first, second = process.record_two_samples(self)
        with self.subTest("the row is otherwise that of a steady process"):
            self.assertEqual(first, ReusedProcess(replaced_after=99).record_two_samples(self)[0])
        self.assertEqual((first["name"], first["kind"]), ("msedgewebview2.exe", "browser"))
        self.assertEqual((first["vram_bytes"], first["started_at"]), (412 * MiB, process.taken - 1))
        self.assertEqual((process.hosts, process.probed), ([None, None], [[], [[11434]]]))
        self.assertEqual((second["name"], second["kind"]), ("llama-server.exe", "LLM"))
        self.assertGreater(second["started_at"], process.taken)

    def test_a_pid_reused_while_its_details_are_read_gives_no_hint(self):
        process = ReusedProcess(replaced_after=1, replacement=RUNTIME, during_read=True)
        first, second = process.record_two_samples(self)
        self.assertEqual((first["name"], first["vram_bytes"]), ("msedgewebview2.exe", 412 * MiB))
        self.assertEqual(process.hosts, [None, WebViewHost("NewHost.exe", "argument")])
        self.assertLess(first["started_at"], second["started_at"])

    def test_a_steady_process_is_opened_once_and_keeps_its_hint(self):
        process = ReusedProcess(replaced_after=99)
        process.record_two_samples(self)
        self.assertEqual(process.hosts, [WebViewHost("OldHost.exe", "argument")] * 2)
        self.assertEqual((process.opened, process.links), (2, 2))

    def test_a_host_named_like_an_ai_runtime_changes_no_classification_or_probing(self):
        for name in ("ollama.exe", "llama-server.exe", "foundrylocald.exe", "Handy.exe"):
            with self.subTest(name=name):
                c = collector({4100: webview(4100, f"--webview-exe-name={name}")}, {4100: 412 * MiB})
                c.inspector._ports = {4100: [11434]}
                with patch("gputaskman.collector.inspect_handy", side_effect=AssertionError("read app files")):
                    row = sample(c, {})[0].procs[0]
                self.assertEqual((row.webview_host.name, row.name, row.kind), (name, "msedgewebview2.exe", "browser"))
                self.assertEqual((row.llm, row.handy), (None, None))
                self.assertEqual(c.prober.mock_calls, [])

    def test_recording_has_no_hint(self):
        c = collector(details())
        out = io.StringIO()
        snaps = []

        def collect():
            snaps.append(sample(c, links())[0])
            return snaps[-1]

        run(make_sample(collect), out, interval=1, duration=0.5, clock=iter([0.0] + [1.0] * 20).__next__,
            sleep=lambda _: None)
        self.assertEqual({r.webview_host.name for r in snaps[0].procs if r.webview_host},
                         {"WhatsApp.exe", "SearchHost.exe"})
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), len(snaps))
        self.assertEqual({p["name"] for p in json.loads(lines[0])["processes"]}, {"msedgewebview2.exe"})
        for text in ("WhatsApp", "SearchHost", "webview_host", "webview-exe-name"):
            self.assertNotIn(text, out.getvalue())

    def test_only_native_windows_rows_are_considered(self):
        for backend in ("nvml", "wsl", "metal"):
            with self.subTest(backend=backend):
                c = collector(details())
                c.counters.device, c.counters.status = None, ""
                c.counters.process_memory_available = c.counters.process_available = True
                c.counters.hidden_unmeasured = False
                with patch("gputaskman.collector.BACKEND", backend), \
                        patch("gputaskman.procinfo._create_time", return_value=100.0), \
                        patch("gputaskman.collector.read_process_link") as reads:
                    snap = c.sample()
                self.assertEqual([r.webview_host for r in snap.procs], [None] * 3)
                reads.assert_not_called()


class FakeWindows:
    """The five calls the reader makes, for a process started at Unix time 100. Not real Windows behaviour."""

    def __init__(self, handle=7, status=0, exit_status=0x103, pid=4210, times=1, path=RUNTIME):
        self.handle, self.status, self.exit_status, self.pid = handle, status, exit_status, pid
        self.times, self.path, self.closed = times, path, []

    def OpenProcess(self, access, inherit, pid):
        self.access = access
        return self.handle

    def CloseHandle(self, handle):
        self.closed.append(handle)

    def NtQueryInformationProcess(self, handle, kind, info, size, needed):
        info._obj.exit_status, info._obj.pid, info._obj.parent = self.exit_status, self.pid, 4220
        return self.status

    def GetProcessTimes(self, handle, created, *others):
        ticks = 116444736000000000 + 100 * 10_000_000
        created._obj.dwHighDateTime, created._obj.dwLowDateTime = ticks >> 32, ticks & 0xffffffff
        return self.times

    def QueryFullProcessImageNameW(self, handle, flags, path, size):
        path.value = self.path or ""
        return self.path is not None


class ProcessLinkTests(unittest.TestCase):
    def read(self, api):
        with patch("gputaskman.webview.sys.platform", "win32"), \
                patch("gputaskman.webview._windows_api", return_value=(api, api)):
            return read_process_link(4210)

    def test_reader_uses_one_limited_handle_and_closes_it(self):
        api = FakeWindows()
        self.assertEqual(self.read(api), ProcessLink("msedgewebview2.exe", 100.0, 4220))
        self.assertEqual((api.access, api.closed), (0x1000, [7]))

    def test_unreadable_or_exited_process_is_unknown_and_leaks_no_handle(self):
        for name, change in {"query refused": {"status": -1073741790}, "exited": {"exit_status": 0},
                             "other pid": {"pid": 5}, "no times": {"times": 0}, "no image": {"path": None}}.items():
            with self.subTest(name):
                api = FakeWindows(**change)
                self.assertIsNone(self.read(api))
                self.assertEqual(api.closed, [7])
        api = FakeWindows(handle=None)
        self.assertIsNone(self.read(api))
        self.assertEqual(api.closed, [])

    @unittest.skipUnless(sys.platform == "win32", "Windows process handles")
    def test_reader_matches_psutil_for_this_process(self):
        me = psutil.Process()
        found = read_process_link(os.getpid())
        self.assertEqual((found.name.casefold(), found.parent), (me.name().casefold(), me.ppid()))
        self.assertAlmostEqual(found.created, me.create_time(), places=3)
        self.assertIsNone(read_process_link(0))

    @unittest.skipIf(sys.platform == "win32", "reads real processes on Windows")
    def test_reader_is_inert_elsewhere(self):
        self.assertIsNone(read_process_link(os.getpid()))


@contextmanager
def no_process_lookups():
    """Fail on any process lookup, under every name a gputaskman module holds it by, even if the caller swallows it."""
    lookups = [(psutil, name) for name in ("Process", "pids", "process_iter", "pid_exists")]
    lookups += [(module, name) for key, module in list(sys.modules.items()) if key.startswith("gputaskman")
                for name, value in vars(module).items() if value in (read_process_link, resolve_webview_host)]
    with ExitStack() as stack:
        mocks = [stack.enter_context(patch.object(owner, name, side_effect=AssertionError("lookup while drawing")))
                 for owner, name in lookups]
        yield
        for mock in mocks:
            mock.assert_not_called()


def visible(widget):
    """What the widget paints on screen, after clipping to its size."""
    return [widget.render_line(y).text for y in range(widget.size.height)]


class WebViewUiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(GpuTaskManager, "poll"))
        self.enterContext(patch("gputaskman.app.BACKEND", "wddm"))
        self.app = GpuTaskManager(interval=60, host=False, system=False)

    async def select(self, pilot, key):
        table = self.app.query_one("#procs", DataTable)
        table.move_cursor(row=table.get_row_index(key))
        await pilot.pause()
        self.assertEqual(self.app.selected_key, key)
        panel = self.app.query_one("#inspector", Static)
        title = self.app.query_one("#inspector-scroll").border_title
        return str(title), "\n".join(getattr(part, "plain", "") for part in panel.content.renderables)

    async def test_likely_hosts_are_visible_without_opening_each_command_line(self):
        snap, _ = sample(collector(details()), links())
        expected = {
            "4100": ("WhatsApp.exe? (WebView2)", "Host hint: WhatsApp.exe? (command line).", "412 MB"),
            "4200": ("SearchHost.exe? (WebView2)", "Host hint: SearchHost.exe? (parent chain).", "154 MB"),
            "4300": ("msedgewebview2.exe", None, "86 MB"),
        }
        async with self.app.run_test(size=(180, 50)) as pilot:
            self.app.apply(snap)
            await pilot.pause()
            table = self.app.query_one("#procs", DataTable)
            self.assertEqual({key: table.get_cell(key, "Process").plain for key in expected},
                             {key: label for key, (label, _, _) in expected.items()})
            for key, (_, hint, size) in expected.items():
                with self.subTest(pid=key):
                    title, text = await self.select(pilot, key)
                    self.assertEqual(title, f"msedgewebview2.exe ({key}) - browser")
                    self.assertIn(f"VRAM {size}", text)
                    self.assertEqual(table.get_cell(key, "VRAM").plain, size)
                    self.assertEqual("Host hint" in text, hint is not None)
                    self.assertIn(hint or "", text)
                    self.assertEqual("May also serve other apps." in text, hint is not None)
                    self.assertEqual(text.count("Chromium GPU process: page tiles"), 1)

    async def test_long_or_markup_names_stay_literal_and_uncertain_on_narrow_and_wide_screens(self):
        long, markup = "Contoso.Desktop.Notifications.Companion.exe", "[bold red]x.exe"
        processes = {
            4100: webview(4100, f"--webview-exe-name={long}"),
            4200: webview(4200, f"--webview-exe-name={markup}"),
            4300: webview(4300, "--webview-exe-name=" + "\u5fae" * 40 + ".exe"),
        }
        snap, _ = sample(collector(processes), {})
        for width in (60, 120):
            with self.subTest(width=width):
                self.app = GpuTaskManager(interval=60, host=False, system=False)
                async with self.app.run_test(size=(width, 50)) as pilot:
                    self.app.apply(snap)
                    await pilot.pause()
                    table = self.app.query_one("#procs", DataTable)
                    rows = visible(table)[1:4]
                    self.assertIn("Contoso.Desktop.Notificatio\u2026? (WebView2)", rows[0])
                    self.assertIn("[bold red]x.exe? (WebView2)", rows[1])
                    self.assertIn("\u2026? (WebView2)", rows[2])
                    self.assertTrue(all(len(line) <= width for line in rows))
                    if width == 120:
                        for size, row in zip(("412 MB", "154 MB", "86 MB"), rows):
                            self.assertIn(size, row)
                    _, text = await self.select(pilot, "4100")
                    self.assertIn(f"Host hint: {long}? (command line)", text)
                    _, text = await self.select(pilot, "4200")
                    self.assertIn(f"Host hint: {markup}? (command line)", text)
                    self.assertIn("Host hint: [bold red]x.exe?", "\n".join(visible(self.app.query_one("#inspector"))))
        self.assertTrue(all(process_label(row).cell_len <= 40 for row in snap.procs))

    async def test_inspector_hint_is_one_line_at_80_columns_and_free_at_120(self):
        async def layout(width, snap):
            self.app = GpuTaskManager(interval=60, host=False, system=False)
            async with self.app.run_test(size=(width, 50)) as pilot:
                self.app.apply(snap)
                await pilot.pause()
                _, text = await self.select(pilot, "4100")
                await pilot.pause()
                return self.app.query_one("#procs").size.height, visible(self.app.query_one("#inspector")), text

        for source, words in (("argument", "command line"), ("ancestor", "parent chain")):
            for width, cost in ((80, 1), (120, 0)):
                with self.subTest(source=source, width=width):
                    snap, _ = sample(collector({4100: webview(4100, "--type=gpu-process")}, {4100: 412 * MiB}), {})
                    plain_rows, _, plain = await layout(width, snap)
                    snap.procs[0].webview_host = WebViewHost("SearchHost.exe", source)
                    rows, painted, text = await layout(width, snap)
                    hint = f"Host hint: SearchHost.exe? ({words}). May also serve other apps."
                    self.assertTrue(any(hint in line for line in painted))
                    self.assertEqual(text.replace(hint + " ", ""), plain)
                    self.assertEqual(plain_rows - rows, cost)

    async def test_same_host_and_same_pid_on_two_gpus_stay_separate_rows(self):
        processes = {pid: webview(pid, "--webview-exe-name=ms-teams.exe") for pid in (4100, 4200)}
        first, _ = sample(collector(processes, {4100: 412 * MiB, 4200: 154 * MiB}), {})
        second, _ = sample(collector(processes, {4100: 86 * MiB}), {})
        async with self.app.run_test(size=(180, 50)) as pilot:
            self.app.apply_all([first, second])
            await pilot.pause()
            table = self.app.query_one("#procs", DataTable)
            sizes = {"0:4100": "412 MB", "0:4200": "154 MB", "1:4100": "86 MB"}
            self.assertEqual({str(key.value) for key in table.rows}, set(sizes))
            for key, size in sizes.items():
                self.assertEqual(table.get_cell(key, "Process").plain, "ms-teams.exe? (WebView2)")
                self.assertEqual(table.get_cell(key, "VRAM").plain, size)
                title, text = await self.select(pilot, key)
                self.assertEqual(title, f"msedgewebview2.exe ({key[2:]}) - browser - GPU {key[0]}")
                self.assertIn(f"VRAM {size}", text)
        self.assertEqual((first.attributed, second.attributed), (566 * MiB, 86 * MiB))

    async def test_reused_pid_and_lost_evidence_update_the_selected_row_and_inspector(self):
        c = collector(details())
        frames = [("WhatsApp.exe? (WebView2)", "WhatsApp.exe", None),
                  ("Notes.exe? (WebView2)", "Notes.exe", webview(4100, "--webview-exe-name=Notes.exe", created=200.0)),
                  ("msedgewebview2.exe", None, webview(4100, "--type=gpu-process", created=300.0))]
        async with self.app.run_test(size=(180, 50)) as pilot:
            for label, host, replacement in frames:
                with self.subTest(label=label):
                    if replacement:
                        c.inspector._cache[4100] = replacement
                    self.app.apply(sample(c, links())[0])
                    await pilot.pause()
                    _, text = await self.select(pilot, "4100")
                    table = self.app.query_one("#procs", DataTable)
                    self.assertEqual(table.get_cell("4100", "Process").plain, label)
                    self.assertEqual("Host hint" in text, host is not None)
                    self.assertIn(f"Host hint: {host}?" if host else "", text)
                    for old in {"WhatsApp.exe", "Notes.exe"} - {host}:
                        self.assertNotIn(old, text)

    async def test_the_process_column_shrinks_when_a_long_hint_goes_away(self):
        def frame(*args, exe=RUNTIME):
            d = webview(4100, *args, exe=exe)
            d.runtimes = ["D3D12", "Vulkan", "D3D11"]
            return sample(collector({4100: d}, {4100: 412 * MiB}), {})[0]

        plain, normal = frame("--type=gpu-process"), frame(exe=r"C:\Apps\normal.exe")
        hinted = frame("--webview-exe-name=Contoso.Desktop.Notifications.exe")
        async with self.app.run_test(size=(80, 24)) as pilot:
            table = self.app.query_one("#procs", DataTable)
            for snap, width in ((plain, 18), (hinted, 40), (plain, 18), (normal, 10)):
                with self.subTest(width=width):
                    self.app.apply(snap)
                    self.assertEqual(table.columns["Process"].content_width, width)
                    await pilot.pause()
                    self.assertEqual(table.columns["Process"].content_width, width)
                    self.assertEqual("412 MB" in visible(table)[1], width != 40)
            self.app.action_cycle_sort()
            await pilot.pause()
            self.assertEqual(table.columns["Process"].content_width, 10)

    async def test_shrinking_the_process_column_keeps_cursor_scroll_and_sorting(self):
        processes = details() | {4100: webview(4100, "--webview-exe-name=Contoso.Desktop.Notifications.exe")}
        hinted, _ = sample(collector(processes), links())
        plain, _ = sample(collector(details() | {4100: webview(4100, "--type=gpu-process")}), links())
        async with self.app.run_test(size=(60, 40)) as pilot:
            table = self.app.query_one("#procs", DataTable)
            self.app.apply(hinted)
            await self.select(pilot, "4200")
            self.app.sort_idx, self.app.sort_reverse = 1, True
            self.app.render_table(hinted)
            await pilot.pause()
            before = [str(row.value) for row in table.rows]
            for snap, offset, width in ((plain, 0, 26), (hinted, 20, 40), (plain, 20, 40), (plain, 0, 26)):
                table.scroll_to(x=offset, animate=False, force=True)
                await pilot.pause()
                self.app.apply(snap)
                await pilot.pause()
                self.assertEqual(table.columns["Process"].content_width, width)
                self.assertEqual((table.scroll_x, self.app.selected_key), (offset, "4200"))
                self.assertEqual(table.cursor_row, table.get_row_index("4200"))
                self.assertEqual([str(row.value) for row in table.rows], before)

    async def test_a_hint_that_comes_and_goes_never_moves_a_scrolled_table(self):
        def frame(*args):
            return sample(collector({4100: webview(4100, *args)}, {4100: 412 * MiB}), {})[0]

        async with self.app.run_test(size=(60, 36)) as pilot:
            table = self.app.query_one("#procs", DataTable)
            long = "--webview-exe-name=Contoso.Desktop.Notifications.exe"
            self.app.apply_all([frame(long), frame("--type=gpu-process")])
            await pilot.pause()
            while self.app.SORT_COLUMNS[self.app.sorts[self.app.sort_idx][0]] != "GPU":
                self.app.action_cycle_sort()
                await pilot.pause()
            offset = table.scroll_x
            self.assertEqual(offset, table.max_scroll_x)
            for hint in ("--type=gpu-process", long, "--type=gpu-process"):
                with self.subTest(hint=hint):
                    self.app.apply_all([frame(hint), frame("--type=gpu-process")])
                    await pilot.pause()
                    self.assertEqual(table.scroll_x, offset)
                    region = table._get_column_region(table.get_column_index("GPU"))
                    self.assertLessEqual(region.right, offset + table.scrollable_content_region.width)
            table.scroll_to(x=0, animate=False, force=True)
            await pilot.pause()
            self.app.render_table(self.app.snap)
            self.assertEqual(table.columns["Process"].content_width, 18)

    async def test_zero_and_unavailable_readings_and_exports_are_the_same_with_and_without_hints(self):
        c = collector(details())
        c.counters.sample.side_effect = lambda: (
            {1: {4100: ProcGpu(dedicated=0, shared=96 * MiB),
                 4200: ProcGpu(available={"engine"}, engines={"3d": 5.0}),
                 4300: ProcGpu(dedicated=86 * MiB, shared=0)}},
            {1: AdapterGpu(dedicated=86 * MiB, shared=96 * MiB)})
        hinted, _ = sample(c, links())
        with patch("gputaskman.collector.resolve_webview_host", return_value=None):
            plain, _ = sample(c, links())
        plain.taken = hinted.taken
        self.assertEqual(sum(r.webview_host is not None for r in hinted.procs), 2)
        async with self.app.run_test(size=(180, 50)) as pilot:
            table = self.app.query_one("#procs", DataTable)
            cells = []
            for snap in (hinted, plain):
                self.app.apply(snap)
                await pilot.pause()
                columns = [str(key.value) for key in table.columns if key.value != "Process"]
                cells.append({str(row.value): [table.get_cell(row, column).plain for column in columns]
                              for row in table.rows})
        self.assertEqual(cells[0], cells[1])
        self.assertEqual({pid: row[columns.index("VRAM")] for pid, row in cells[0].items()},
                         {"4100": "0 MB", "4200": "n/a", "4300": "86 MB"})
        data = to_dict(hinted)
        self.assertEqual({p["pid"]: p["vram_bytes"] for p in data["processes"]}, {4100: 0, 4200: None, 4300: 86 * MiB})
        self.assertEqual((to_text(hinted), json.dumps(data)), (to_text(plain), json.dumps(to_dict(plain))))

    async def test_a_redacted_value_is_never_shown_as_a_host(self):
        processes = {4100: webview(4100, "--api-key", "--webview-exe-name=PrivateValue.exe")}
        snap, _ = sample(collector(processes, {4100: 412 * MiB}), {})
        async with self.app.run_test(size=(120, 50)) as pilot:
            self.app.apply(snap)
            await pilot.pause()
            _, text = await self.select(pilot, "4100")
            shown = text + "\n".join(visible(self.app.query_one("#procs")))
            self.assertNotIn("PrivateValue", shown)
            self.assertIn("--api-key ***", shown)

    async def test_sorting_and_redraws_use_the_real_name_and_look_nothing_up(self):
        snap, _ = sample(collector(details()), links())
        async with self.app.run_test(size=(120, 50)) as pilot:
            with no_process_lookups():
                self.app.apply(snap)
                await pilot.pause()
                _, text = await self.select(pilot, "4100")
                self.assertIn("Host hint: WhatsApp.exe?", text)
                self.app.sort_idx = next(i for i, (name, _) in enumerate(self.app.sorts) if name == "name")
                with patch("gputaskman.app.process_label", wraps=process_label) as labels:
                    for _ in range(3):
                        self.app.render_table(snap)
                        self.app.render_inspector()
                self.assertEqual([call.args[0].pid for call in labels.call_args_list], [4100, 4200, 4300] * 3)
                self.app.sort_reverse = True
                self.assertEqual([row.pid for row in self.app.visible_rows(snap)], [4300, 4200, 4100])
                _, text = await self.select(pilot, "4200")
                self.assertIn("Host hint: SearchHost.exe?", text)
                await pilot.resize_terminal(60, 40)
                await pilot.pause()
                self.assertEqual(self.app.selected_key, "4200")


if __name__ == "__main__":
    unittest.main()
