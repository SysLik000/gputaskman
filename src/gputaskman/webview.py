"""Likely host application of a WebView2 process: a display hint, never ownership.

WebView2 can share its browser and GPU processes between applications, so neither a launch argument nor an
ancestor says how much GPU memory belongs to one app. A hint never changes the process name, its kind, its
bytes or any export.
"""

from __future__ import annotations

import ctypes
import ntpath
import sys
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from functools import cache
from string import ascii_lowercase, ascii_uppercase
from typing import Literal

from .procinfo import ProcDetail, is_secret_flag

RUNTIME = "msedgewebview2.exe"
HOST_FLAG = "--webview-exe-name"
MAX_PARENT_LINKS = 4
SAME_START_SECS = 0.001
MAX_NAME = 255
ASCII_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)
NOT_HOSTS = frozenset({
    "applicationframehost.exe", "backgroundtaskhost.exe", "browser_broker.exe", "cmd.exe", "conhost.exe",
    "credentialuibroker.exe", "cscript.exe", "csrss.exe", "ctfmon.exe", "dllhost.exe", "explorer.exe", "lsass.exe",
    "microsoftedgeupdate.exe", "openconsole.exe", "powershell.exe", "pwsh.exe", "rundll32.exe", "runtimebroker.exe",
    "services.exe", "sihost.exe", "smss.exe", "svchost.exe", "systemsettingsbroker.exe", "taskhostw.exe",
    "unsecapp.exe", "userinit.exe", "useroobebroker.exe", "windowsterminal.exe", "wininit.exe", "winlogon.exe",
    "wmiprvse.exe", "wscript.exe", "wt.exe",
})


@dataclass(frozen=True)
class WebViewHost:
    name: str
    source: Literal["argument", "ancestor"]


@dataclass(frozen=True)
class ProcessLink:
    """One running process, read through a single handle so its fields cannot mix two owners of a PID."""

    name: str
    created: float
    parent: int


def _is_runtime(name: str) -> bool:
    return name.translate(ASCII_LOWER) == RUNTIME


def _valid_name(name: str) -> bool:
    return (len(".exe") < len(name) <= MAX_NAME and name.casefold().endswith(".exe") and name == name.strip()
            and name.isprintable() and not any(c in '<>:"/\\|?*' for c in name) and not _is_runtime(name))


def host_argument(cmdline: list[str]) -> str | None:
    """The app WebView2 was told it runs for: None when the flag is absent, "" when it is there but unusable.
    A value the inspector would redact is never used, even when a secret flag is the first token."""
    values, hidden = [], any(is_secret_flag(arg) for arg in cmdline[:1])
    for arg in cmdline[1:]:
        if arg == "--":
            break
        if hidden:
            hidden = False
            continue
        key, separator, value = arg.partition("=")
        if is_secret_flag(key):
            hidden = not separator
        elif key == HOST_FLAG:
            values.append(value)
    if not values:
        return None
    return values[0] if _valid_name(values[0]) and len({v.translate(ASCII_LOWER) for v in values}) == 1 else ""


def resolve_webview_host(d: ProcDetail, read_link: Callable[[int], ProcessLink | None]) -> WebViewHost | None:
    """The host hint for one process, or None. The process is read again first: if its start time changed or is
    unknown, the PID may have a new owner and there is no hint. Parents are only read when the arguments carry no
    host flag. The process name must agree with the executable, because psutil can guess an unreadable path from
    the arguments."""
    if not (_is_runtime(d.name) and _is_runtime(ntpath.basename(d.exe)) and d.create_time and d.cmdline):
        return None
    reported = host_argument(d.cmdline)
    if reported == "":
        return None
    child = read_link(d.pid)
    if child is None or not _is_runtime(child.name) or abs(child.created - d.create_time) > SAME_START_SECS:
        return None
    if reported:
        return WebViewHost(reported, "argument")
    seen = {d.pid}
    for _ in range(MAX_PARENT_LINKS):
        pid = child.parent
        if pid <= 4 or pid in seen:
            return None
        seen.add(pid)
        parent = read_link(pid)
        if parent is None or not 0 < parent.created <= child.created:
            return None
        if not _is_runtime(parent.name):
            known = _valid_name(parent.name) and parent.name.casefold() not in NOT_HOSTS
            return WebViewHost(parent.name, "ancestor") if known else None
        child = parent
    return None


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 0x103
FILETIME_UNIX_EPOCH = 116444736000000000
MAX_PATH_CHARS = 32768


class _BasicInformation(ctypes.Structure):
    _fields_ = [("exit_status", wintypes.LONG), ("peb", ctypes.c_void_p), ("affinity", ctypes.c_size_t),
                ("priority", wintypes.LONG), ("pid", ctypes.c_size_t), ("parent", ctypes.c_size_t)]


@cache
def _windows_api():
    kernel, nt = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    nt.NtQueryInformationProcess.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
    nt.NtQueryInformationProcess.restype = wintypes.LONG
    return kernel, nt


def read_process_link(pid: int) -> ProcessLink | None:
    """Name, start time and parent PID of one running Windows process; None when any of them is unreadable.
    psutil's parent lookup lists every process on each call, so this asks about the one PID instead. It uses
    limited query rights: no command line, process memory or files are read."""
    if sys.platform != "win32":
        return None
    kernel, nt = _windows_api()
    handle = kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        info = _BasicInformation()
        if (nt.NtQueryInformationProcess(handle, 0, ctypes.byref(info), ctypes.sizeof(info), None) < 0
                or info.exit_status != STILL_ACTIVE or info.pid != pid):
            return None
        created, exited, system, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(system), ctypes.byref(user)):
            return None
        path, size = ctypes.create_unicode_buffer(MAX_PATH_CHARS), wintypes.DWORD(MAX_PATH_CHARS)
        if not kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
            return None
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return ProcessLink(ntpath.basename(path.value), (ticks - FILETIME_UNIX_EPOCH) / 1e7, info.parent)
    finally:
        kernel.CloseHandle(handle)
