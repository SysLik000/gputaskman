"""Parent and ancestor labels for embedded Chromium GPU rows, on synthetic processes."""

from __future__ import annotations

import json
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from textual.widgets import DataTable, Static

from gputaskman.app import GpuTaskManager
from gputaskman.collector import Collector
from gputaskman.dxgi import Adapter
from gputaskman.nvml import NvDevice
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector
from gputaskman.webview import ProcessLink
from gputaskman.wslhost import parse_line

GiB = 1 << 30
MiB = 1 << 20
WEBVIEW = r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application\143.0\msedgewebview2.exe"
CEF = r"C:\Program Files\Contoso\CefSharp.BrowserSubprocess.exe"
WSL_LUID = "luid_0x00000000_0x0000ff9b_phys_0"
WSL_KEY = 0xFF9B
USED = 3 * GiB


def detail(pid, name, exe, *args, created=100.0):
    return ProcDetail(pid, name, exe=exe, cmdline=[exe, *args], create_time=created)


def collector(backend, processes, sizes, *, host=None, adapter=None):
    adapter = adapter or Adapter(1, "NVIDIA Test", 0x10DE, 16 * GiB, 0, False)
    c = Collector.__new__(Collector)
    c.adapter = adapter
    c.adapters = [adapter]
    c.drm_card = None
    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, host, ""
    c.nvml = Mock(ok=False)
    c.amdsmi = Mock(status="")
    c.adl = Mock()
    c.counters = Mock(host_procs={})
    if backend == "metal":
        c.counters.device = NvDevice(index=0, name="Apple GPU", driver_model="Metal",
                                     mem_total=16 * GiB, mem_used=sum(v for v in sizes.values() if v),
                                     source="IOKit")
        c.counters.status = ""
        c.counters.process_memory_available = c.counters.process_available = True
        c.counters.hidden_unmeasured = False
        key = adapter.luid
        procs = {pid: ProcGpu(dedicated=size, shared=0) for pid, size in sizes.items()}
        c.counters.sample.side_effect = lambda: ({key: procs}, {key: AdapterGpu(dedicated=sum(sizes.values()), shared=0)})
    elif backend == "wsl":
        key = adapter.luid
        procs = {pid: ProcGpu(attributed=False) for pid in sizes}
        c.counters.sample.side_effect = lambda: ({key: procs}, {key: AdapterGpu(dedicated=USED, shared=0)})
        c._host_luid = None
        c._host_restarted = time.time()
        c.tracker = None
        c._own_start = time.time()
    else:
        key = adapter.luid
        procs = {pid: ProcGpu(dedicated=size, shared=0) for pid, size in sizes.items()}
        c.counters.sample.side_effect = lambda: ({key: procs}, {key: AdapterGpu(dedicated=sum(sizes.values()) or USED,
                                                                              shared=0)})
    c.inspector = ProcInspector()
    c.inspector._cache = dict(processes)
    c.inspector._ports_time = float("inf")
    c.inspector.needs_scan = Mock(return_value=False)
    c.prober = Mock()
    return c


def windows_host(rows, names):
    payload = json.dumps({"s": rows, "n": names})
    sample = parse_line(payload, now=time.time())

    class Stream:
        status = "ok"
        ended = False

        def latest(self):
            return sample

        def close(self):
            pass

    return Stream()


class Readers:
    def __init__(self, local, windows=None, details=None):
        self.local = dict(local)
        self.windows = dict(windows or {})
        self.details = details or {}

    def link(self, pid):
        return self.local.get(pid)

    def windows_link(self, pid):
        return self.windows.get(pid)

    def any_link(self, pid):
        return self.local.get(pid) or self.windows.get(pid)

    def process(self, pid):
        link = self.any_link(pid)
        if link is None:
            raise OSError(pid)
        stored = self.details.get(pid)

        def parent():
            return None if link.parent <= 0 else self.process(link.parent)

        return SimpleNamespace(
            pid=pid, ppid=lambda: link.parent, parent=parent, name=lambda: link.name,
            create_time=lambda: link.created, exe=lambda: stored.exe if stored else link.name,
            cmdline=lambda: list(stored.cmdline) if stored else [link.name],
            is_running=lambda: True)


def sample(c, backend, readers):
    created = {pid: d.create_time for pid, d in c.inspector._cache.items()}
    created.update({pid: link.created for pid, link in readers.local.items()})
    created.update({pid: link.created for pid, link in readers.windows.items()})
    with ExitStack() as stack:
        stack.enter_context(patch("gputaskman.collector.BACKEND", backend))
        stack.enter_context(patch("gputaskman.procinfo._create_time",
                                  side_effect=lambda pid: created.get(pid, 0.0)))
        stack.enter_context(patch("gputaskman.collector.read_process_link", side_effect=readers.any_link))
        stack.enter_context(patch("gputaskman.webview.read_process_link", side_effect=readers.any_link))
        stack.enter_context(patch("psutil.Process", side_effect=readers.process))
        return c.sample()


class ChromiumAncestryUiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(GpuTaskManager, "poll"))

    async def select(self, app, pilot, key):
        table = app.query_one("#procs", DataTable)
        table.move_cursor(row=table.get_row_index(key))
        await pilot.pause()
        self.assertEqual(app.selected_key, key)
        panel = app.query_one("#inspector", Static)
        title = app.query_one("#inspector-scroll").border_title
        return str(title), "\n".join(getattr(part, "plain", "") for part in panel.content.renderables)

    async def inspect(self, backend, snap, key):
        with patch("gputaskman.app.BACKEND", backend):
            app = GpuTaskManager(interval=60, host=False, system=False)
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                return await self.select(app, pilot, key)

    async def test_nested_webview2_gpu_row_shows_parent_and_two_hop_ancestor(self):
        processes = {3000: detail(3000, "msedgewebview2.exe", WEBVIEW, "--type=gpu-process")}
        readers = Readers({
            3000: ProcessLink("msedgewebview2.exe", 100.0, 2000),
            2000: ProcessLink("msedgewebview2.exe", 90.0, 1000),
            1000: ProcessLink("WhatsApp.exe", 80.0, 900),
        }, details=processes)
        snap = sample(collector("wddm", processes, {3000: 412 * MiB}), "wddm", readers)
        row = next(r for r in snap.procs if r.pid == 3000)
        self.assertEqual(row.pid, 3000)
        self.assertEqual(row.gpu.dedicated, 412 * MiB)
        title, text = await self.inspect("wddm", snap, "3000")
        self.assertEqual(title, "msedgewebview2.exe (3000) - browser")
        self.assertIn("VRAM 412 MB", text)
        self.assertIn("Parent · msedgewebview2.exe [2000]", text)
        self.assertIn("Ancestor (2 hops) · WhatsApp.exe [1000]", text)

    async def test_cefsharp_uses_os_parent_not_a_misleading_999_argument(self):
        processes = {3000: detail(3000, "CefSharp.BrowserSubprocess.exe", CEF, "--type=gpu-process",
                                  "--parent-process-id=999")}
        readers = Readers({
            3000: ProcessLink("CefSharp.BrowserSubprocess.exe", 100.0, 2000),
            2000: ProcessLink("CefSharp.BrowserSubprocess.exe", 90.0, 1000),
            1000: ProcessLink("Contoso.exe", 80.0, 900),
            999: ProcessLink("FakeHost.exe", 70.0, 1),
        }, details=processes)
        snap = sample(collector("wddm", processes, {3000: 412 * MiB}), "wddm", readers)
        title, text = await self.inspect("wddm", snap, "3000")
        self.assertEqual(title, "CefSharp.BrowserSubprocess.exe (3000) - app")
        self.assertIn("VRAM 412 MB", text)
        self.assertIn("Parent · CefSharp.BrowserSubprocess.exe [2000]", text)
        self.assertIn("Ancestor (2 hops) · Contoso.exe [1000]", text)
        self.assertNotIn("[999]", text)
        self.assertNotIn("FakeHost.exe", text)

    async def test_linux_qt_two_hop_ancestor(self):
        exe = "/usr/lib/qt6/libexec/QtWebEngineProcess"
        processes = {3000: detail(3000, "QtWebEngineProcess", exe, "--type=gpu-process")}
        readers = Readers({
            3000: ProcessLink("QtWebEngineProcess", 100.0, 2000),
            2000: ProcessLink("QtWebEngineProcess", 90.0, 1000),
            1000: ProcessLink("Notes", 80.0, 1),
        }, details=processes)
        snap = sample(collector("nvml", processes, {3000: 412 * MiB}), "nvml", readers)
        title, text = await self.inspect("nvml", snap, "3000")
        self.assertEqual(title, "QtWebEngineProcess (3000) - app")
        self.assertIn("VRAM 412 MB", text)
        self.assertIn("Parent · QtWebEngineProcess [2000]", text)
        self.assertIn("Ancestor (2 hops) · Notes [1000]", text)

    async def test_macos_electron_parent(self):
        exe = "/Applications/Slack.app/Contents/Frameworks/Slack Helper (GPU).app/Contents/MacOS/Slack Helper (GPU)"
        processes = {3000: detail(3000, "Slack Helper (GPU)", exe, "--type=gpu-process")}
        readers = Readers({
            3000: ProcessLink("Slack Helper (GPU)", 100.0, 2000),
            2000: ProcessLink("Slack", 90.0, 1),
        }, details=processes)
        adapter = Adapter(1, "Apple GPU", 0x106B, 16 * GiB, 0, False)
        snap = sample(collector("metal", processes, {3000: 412 * MiB}, adapter=adapter), "metal", readers)
        title, text = await self.inspect("metal", snap, "3000")
        self.assertEqual(title, "Slack Helper (GPU) (3000) - app")
        self.assertIn("412 MB", text)
        self.assertIn("Parent · Slack [2000]", text)

    async def test_two_wsl_electron_trees_keep_their_own_ancestors(self):
        processes = {
            3100: detail(3100, "electron", "/opt/Slack/electron", "--type=gpu-process"),
            3200: detail(3200, "electron", "/opt/Discord/electron", "--type=gpu-process"),
        }
        readers = Readers({
            3100: ProcessLink("electron", 100.0, 2100),
            2100: ProcessLink("electron", 90.0, 1100),
            1100: ProcessLink("Slack", 80.0, 1),
            3200: ProcessLink("electron", 100.0, 2200),
            2200: ProcessLink("electron", 90.0, 1200),
            1200: ProcessLink("Discord", 80.0, 1),
        }, details=processes)
        host = windows_host(
            [["dedicated usage", WSL_LUID, USED],
             ["local usage", f"pid_42_{WSL_LUID}", USED]],
            {"42": "vmwp"})
        adapter = Adapter(WSL_KEY, "NVIDIA Test", 0x10DE, 16 * GiB, 0, False)
        snap = sample(collector("wsl", processes, {3100: None, 3200: None}, host=host, adapter=adapter),
                      "wsl", readers)
        first_title, first = await self.inspect("wsl", snap, "3100")
        second_title, second = await self.inspect("wsl", snap, "3200")
        self.assertEqual(first_title, "electron (3100) - app")
        self.assertEqual(second_title, "electron (3200) - app")
        self.assertIn("Parent · electron [2100]", first)
        self.assertIn("Ancestor (2 hops) · Slack [1100]", first)
        self.assertNotIn("Discord", first)
        self.assertNotIn("[2200]", first)
        self.assertIn("Parent · electron [2200]", second)
        self.assertIn("Ancestor (2 hops) · Discord [1200]", second)
        self.assertNotIn("Slack", second)
        self.assertNotIn("[2100]", second)

    async def test_wsl_guest_and_windows_host_rows_use_their_own_namespaces(self):
        processes = {3000: detail(3000, "electron", "/opt/Notes/electron", "--type=gpu-process")}
        readers = Readers({
            3000: ProcessLink("electron", 100.0, 2000),
            2000: ProcessLink("NotesLinux", 90.0, 1),
        }, windows={
            3000: ProcessLink("msedgewebview2.exe", 100.0, 2000),
            2000: ProcessLink("WhatsApp.exe", 90.0, 900),
        }, details=processes)
        host = windows_host(
            [["dedicated usage", WSL_LUID, USED],
             ["local usage", f"pid_42_{WSL_LUID}", 2 * GiB],
             ["local usage", f"pid_3000_{WSL_LUID}", 412 * MiB],
             ["non local usage", f"pid_3000_{WSL_LUID}", 0]],
            {"42": "vmwp", "3000": "msedgewebview2"})
        adapter = Adapter(WSL_KEY, "NVIDIA Test", 0x10DE, 16 * GiB, 0, False)
        snap = sample(collector("wsl", processes, {3000: None}, host=host, adapter=adapter), "wsl", readers)
        guest_title, guest = await self.inspect("wsl", snap, "3000")
        host_title, host_text = await self.inspect("wsl", snap, "w3000")
        self.assertEqual(guest_title, "electron (3000) - app")
        self.assertEqual(host_title, "msedgewebview2.exe (Windows PID 3000) - browser")
        self.assertIn("Parent · NotesLinux [2000]", guest)
        self.assertNotIn("WhatsApp.exe", guest)
        self.assertNotIn("msedgewebview2.exe", guest)
        self.assertIn("Parent · WhatsApp.exe [2000]", host_text)
        self.assertIn("VRAM 412 MB", host_text)
        self.assertNotIn("NotesLinux", host_text)

    async def test_broker_stops_the_walk_before_a_nicer_ancestor(self):
        processes = {3000: detail(3000, "msedgewebview2.exe", WEBVIEW, "--type=gpu-process")}
        readers = Readers({
            3000: ProcessLink("msedgewebview2.exe", 100.0, 2000),
            2000: ProcessLink("msedgewebview2.exe", 90.0, 1500),
            1500: ProcessLink("RuntimeBroker.exe", 80.0, 1000),
            1000: ProcessLink("WhatsApp.exe", 70.0, 900),
        }, details=processes)
        snap = sample(collector("wddm", processes, {3000: 412 * MiB}), "wddm", readers)
        title, text = await self.inspect("wddm", snap, "3000")
        self.assertEqual(title, "msedgewebview2.exe (3000) - browser")
        self.assertIn("VRAM 412 MB", text)
        self.assertIn("Parent · msedgewebview2.exe [2000]", text)
        self.assertNotIn("WhatsApp.exe", text)
        self.assertNotIn("Ancestor (3 hops)", text)


if __name__ == "__main__":
    unittest.main()
