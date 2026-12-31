"""Parent and ancestor labels for embedded Chromium GPU processes: display only, never ownership."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

from .procinfo import ProcDetail
from .webview import NOT_HOSTS, ProcessLink

MAX_HOPS = 4
SAME_START_SECS = 0.001
RUNTIME_NAMES = frozenset({
    "msedgewebview2.exe", "cefsharp.browsersubprocess.exe", "qtwebengineprocess", "qtwebengineprocess.exe",
    "electron", "electron.exe",
})
PROC_PIDTBSDINFO = 3
MAXCOMLEN = 16
PROC_PIDPATHINFO_MAXSIZE = 4096


@dataclass(frozen=True)
class ChromiumAncestry:
    hops: tuple[tuple[int, str, int], ...]

    def lines(self, prefix: str = "") -> list[str]:
        out = []
        for hop, name, pid in self.hops:
            label = f"{prefix}{pid}"
            if hop == 1:
                out.append(f"Parent · {name} [{label}]")
            else:
                out.append(f"Ancestor ({hop} hops) · {name} [{label}]")
        return out


def _fold(name: str) -> str:
    return name.casefold()


def is_runtime(name: str) -> bool:
    folded = _fold(name)
    return folded in RUNTIME_NAMES or folded.endswith(" helper (gpu)") or folded.endswith(" helper")


def is_stop(name: str) -> bool:
    folded = _fold(name)
    return folded in NOT_HOSTS or folded in {"system", "memcompression", "idle"}


def eligible(detail: ProcDetail, name: str) -> bool:
    if is_runtime(name) or is_runtime(detail.name):
        return True
    return any(arg == "--type=gpu-process" for arg in detail.cmdline)


def resolve_ancestry(pid: int, name: str, created: float,
                     read_link: Callable[[int], ProcessLink | None]) -> ChromiumAncestry | None:
    child = read_link(pid)
    if child is None or not child.name:
        return None
    if name and _fold(child.name) != _fold(name) and not (is_runtime(child.name) and is_runtime(name)):
        stripped = name[:-4] if name.casefold().endswith(".exe") else name
        truncated = len(name) == 15 and _fold(child.name).startswith(_fold(name))
        if (not truncated and _fold(child.name) != _fold(stripped)
                and _fold(child.name) + ".exe" != _fold(name)):
            return None
    if not created or not child.created or abs(child.created - created) > SAME_START_SECS:
        return None
    hops = []
    seen = {pid}
    current = child
    for hop in range(1, MAX_HOPS + 1):
        parent_pid = current.parent
        if parent_pid <= 0 or parent_pid in seen:
            break
        seen.add(parent_pid)
        parent = read_link(parent_pid)
        if parent is None or not parent.name or not parent.created or parent.created > current.created:
            break
        hops.append((hop, parent.name, parent_pid))
        if is_stop(parent.name) or not is_runtime(parent.name):
            break
        current = parent
    return ChromiumAncestry(tuple(hops)) if hops else None


def host_reader(links: dict[int, ProcessLink]) -> Callable[[int], ProcessLink | None]:
    bound = dict(links)

    def read(pid: int) -> ProcessLink | None:
        return bound.get(pid)

    return read


def _linux_stat(pid: int) -> tuple[int, int, str] | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            data = fh.read()
        body = data.rsplit(")", 1)[1].split()
        return int(data.split("(", 1)[0]), int(body[1]), body[19]
    except (OSError, IndexError, ValueError):
        return None


def _linux_name(pid: int, comm_fallback: str) -> str:
    try:
        return os.path.basename(os.readlink(f"/proc/{pid}/exe")) or comm_fallback
    except OSError:
        return comm_fallback


def _linux_created(start_ticks: str) -> float | None:
    try:
        ticks = os.sysconf("SC_CLK_TCK")
        with open("/proc/stat", encoding="ascii") as fh:
            boot = next(int(line.split()[1]) for line in fh if line.startswith("btime "))
        return boot + int(start_ticks) / ticks
    except (OSError, StopIteration, ValueError, ZeroDivisionError):
        return None


def read_linux_process_link(pid: int) -> ProcessLink | None:
    if pid <= 0:
        return None
    first = _linux_stat(pid)
    if first is None or first[0] != pid:
        return None
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            data = fh.read()
        comm = data.split("(", 1)[1].rsplit(")", 1)[0]
        mid = data.rsplit(")", 1)[1].split()
        if int(data.split("(", 1)[0]) != pid or mid[19] != first[2] or int(mid[1]) != first[1]:
            return None
    except (OSError, IndexError, ValueError):
        return None
    name = _linux_name(pid, comm)
    created = _linux_created(first[2])
    second = _linux_stat(pid)
    if (second is None or second[0] != pid or second[2] != first[2] or second[1] != first[1]
            or not name or created is None or created <= 0):
        return None
    return ProcessLink(name, created, first[1])


class _ProcBsdInfo(ctypes.Structure):
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32), ("pbi_status", ctypes.c_uint32), ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32), ("pbi_ppid", ctypes.c_uint32), ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32), ("pbi_ruid", ctypes.c_uint32), ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32), ("pbi_svgid", ctypes.c_uint32), ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * MAXCOMLEN), ("pbi_name", ctypes.c_char * (2 * MAXCOMLEN)),
        ("pbi_nfiles", ctypes.c_uint32), ("pbi_pgid", ctypes.c_uint32), ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32), ("e_tpgid", ctypes.c_uint32), ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64), ("pbi_start_tvusec", ctypes.c_uint64),
    ]


_libproc = None


def _macos_libproc():
    global _libproc
    if _libproc is None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        lib.proc_pidpath.restype = ctypes.c_int
        _libproc = lib
    return _libproc


def _macos_bsd(pid: int) -> _ProcBsdInfo | None:
    info = _ProcBsdInfo()
    lib = _macos_libproc()
    if lib.proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, ctypes.byref(info), ctypes.sizeof(info)) != ctypes.sizeof(info):
        return None
    if info.pbi_pid != pid:
        return None
    return info


def read_macos_process_link(pid: int) -> ProcessLink | None:
    if pid <= 0:
        return None
    first = _macos_bsd(pid)
    if first is None:
        return None
    buf = ctypes.create_string_buffer(PROC_PIDPATHINFO_MAXSIZE)
    path = ""
    if _macos_libproc().proc_pidpath(pid, buf, len(buf)) > 0:
        path = buf.value.decode("utf-8", "replace")
    name = os.path.basename(path) if path else (first.pbi_name or first.pbi_comm).decode("utf-8", "replace")
    created = first.pbi_start_tvsec + first.pbi_start_tvusec / 1e6
    second = _macos_bsd(pid)
    if (second is None or second.pbi_pid != pid or second.pbi_ppid != first.pbi_ppid
            or second.pbi_start_tvsec != first.pbi_start_tvsec
            or second.pbi_start_tvusec != first.pbi_start_tvusec or not name or created <= 0):
        return None
    return ProcessLink(name, created, int(first.pbi_ppid))


def read_unix_process_link(pid: int) -> ProcessLink | None:
    if sys.platform == "darwin":
        return read_macos_process_link(pid)
    if sys.platform.startswith("linux"):
        return read_linux_process_link(pid)
    return None
