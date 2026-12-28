"""Run one standalone D3D12 recovery check under a Windows watchdog."""

import argparse
import ctypes as c
from ctypes.wintypes import DWORD, HANDLE
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


class Memory(c.Structure):
    """PROCESS_MEMORY_COUNTERS_EX from psapi.h."""
    _fields_ = [("cb", DWORD), ("PageFaultCount", DWORD)] + [
        (name, c.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")
    ]


def sample(kernel, handle):
    memory = Memory(cb=c.sizeof(Memory))
    handles = DWORD()
    if not kernel.K32GetProcessMemoryInfo(handle, c.byref(memory), memory.cb):
        raise c.WinError(c.get_last_error())
    if not kernel.GetProcessHandleCount(handle, c.byref(handles)):
        raise c.WinError(c.get_last_error())
    return dict(commitBytes=memory.PrivateUsage, workingSetBytes=memory.WorkingSetSize,
                peakCommitBytes=memory.PeakPagefileUsage, peakWorkingSetBytes=memory.PeakWorkingSetSize,
                handles=handles.value)


def dump_child(child, handle, path):
    import msvcrt

    dbghelp = c.WinDLL("dbghelp.dll", use_last_error=True, winmode=0x800)  # System32
    with path.open("x+b") as output:
        file = HANDLE(msvcrt.get_osfhandle(output.fileno()))
        # MiniDumpNormal (all thread stacks) | MiniDumpWithThreadInfo
        if not dbghelp.MiniDumpWriteDump(handle, DWORD(child.pid), file, 0x1000, None, None, None):
            raise c.WinError(c.get_last_error())
        output.seek(0)
        if output.read(4) != b"MDMP":
            raise ValueError("Missing minidump header")


def check_manifest(path, args):
    """Stream the completed log once. Repeated captures replace the previous PNG."""
    captures = {}
    seen = set()
    last = {}
    removals = refused = cycles = 0
    histories = setups = trials = layouts = 0
    duration = 0
    with path.open("rb") as source:
        for line in source:
            if not line.endswith(b"\n"):
                raise ValueError("Truncated manifest")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected a manifest object")
            if not seen and (row.get("action"), row.get("cycles"), row.get("seconds")) != (
                    args.mode, args.cycles, args.seconds):
                raise ValueError("Manifest does not match the requested run")
            if "failure" in row or row.get("unexpectedErrors", 0) != 0:
                raise ValueError(row.get("failure", "Validation errors in manifest"))
            if "capture" in row:
                name = row["capture"]
                if Path(name).name != name or not name.endswith(".png"):
                    raise ValueError("Invalid capture filename")
                captures[name] = row["sha256"]
            removals += "applicationRemoval" in row
            refused += "editRefused" in row
            setups += "setupMs" in row
            if "skinBytes" in row:
                # First setup is a separate-output control with ordinary weights.
                # Every recreation must rebuild exactly the requested layout.
                stride = args.weight_stride if layouts else 64
                vertices = ((32 << 20) // (64 + args.weight_stride) + 5) & ~1
                expected_rows = vertices // 2 if stride != 64 else vertices
                expected_bytes = vertices * (64 + stride if layouts else 192)
                if (setups != layouts + 1 or row.get("weightStride") != stride or
                        row.get("weightRows") != expected_rows or row.get("vertices") != vertices or
                        row["skinBytes"] != expected_bytes):
                    raise ValueError("Unexpected recovery weight layout")
                layouts += 1
            if "historyFrames" in row:
                if row["historyFrames"] != histories % 3:
                    raise ValueError("Missing or repeated temporal history age")
                histories += 1
            if "interruptedAfterBatch" in row:
                if (row["interruptedAfterBatch"], row["simulatedStagingRefusals"], row["retryBatches"]) != (1, 1, 2):
                    raise ValueError("Incomplete upload retry")
                trials += 1
            if "cycleMs" in row:
                cycles += 1
                if row["cycle"] != cycles or row["frames"] != 57 or not duration <= row["elapsedMs"] < math.inf:
                    raise ValueError("Missing or repeated streaming cycle")
                duration = row["elapsedMs"]
            seen.update(row)
            last = row

    needed = {"adapter", "input", "setupMs", "memory", "capture", "unexpectedErrors"}
    needed.add("cycleMs" if args.mode == "--stress" else "fileReads")
    if needed - seen:
        raise ValueError(f"Missing evidence: {sorted(needed - seen)}")
    expected = args.cycles if args.mode == "--lose-device" else 0
    if removals != expected or refused != expected:
        raise ValueError("Inconsistent device loss reports")
    if last.get("stage") != "passed" or last.get("cycle", 0) < args.cycles or last.get("frame", 0) <= 0:
        raise ValueError("Missing final progress or incomplete run")
    if args.mode == "--stress":
        if cycles != last["cycle"] or duration < args.seconds * 1000:
            raise ValueError("Missing streaming measurements or duration")
    elif setups != args.cycles + 2 or histories != setups * 6 or trials != 1 or layouts != setups:
        raise ValueError("Incomplete device, upload or history checks")
    for name, digest in captures.items():
        if hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Capture hash mismatch: {name}")
    return dict(cycles=last["cycle"], frames=last["frame"], captures=len(captures))


def watch(command, args, write):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    manifest = args.output / "manifest.jsonl"
    dump = args.output.with_name(args.output.name + ".timeout.dmp")
    child = subprocess.Popen(command)
    try:
        # Keep CPython's original process handle throughout. Never reopen by PID.
        handle = HANDLE(int(child._handle))
        start = progress = time.monotonic()
        size = count = 0
        write(pid=child.pid, interval=args.interval, timeout=args.timeout, action=args.mode)
        while child.poll() is None:
            try:
                metrics = sample(kernel, handle)
            except OSError:
                if child.poll() is not None:
                    break
                raise
            try:
                with manifest.open("rb") as source:
                    current = source.seek(0, 2)
            except FileNotFoundError:
                current = 0
            now = time.monotonic()
            if current > size:
                progress, size = now, current
            count += 1
            write(elapsed=round(now - start, 3), idle=round(now - progress, 3),
                  manifestBytes=current, **metrics)
            if now - progress >= args.timeout and child.poll() is None:
                write(event="timeout", pid=child.pid)
                try:
                    dump_child(child, handle, dump)
                    write(dump=str(dump))
                except (OSError, ValueError) as error:
                    write(dumpError=str(error))
                finally:
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=10)
                write(status="timeout", childExit=child.returncode)
                return 124
            try:
                child.wait(timeout=args.interval)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)

    if child.returncode:
        write(status="child-error", childExit=child.returncode)
        return 1
    try:
        if not count:
            raise ValueError("No process samples")
        result = check_manifest(manifest, args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        write(status="incomplete", childExit=0, error=str(error))
        return 2
    write(status="passed", childExit=0, samples=count, **result)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--timeout", type=float, default=120, help="seconds without manifest growth (120)")
    parser.add_argument("--interval", type=float, default=0.25, help="seconds between samples (0.25)")
    parser.add_argument("executable", type=Path)
    parser.add_argument("adapter")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("--recreate", "--lose-device", "--stress"):
        mode.add_argument(name, dest="mode", action="store_const", const=name)
    parser.add_argument("cycles", type=int)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--weight-stride", type=int, choices=(32, 48, 64))
    args = parser.parse_args()
    if args.weight_stride is not None and args.mode == "--stress":
        parser.error("--weight-stride requires --recreate or --lose-device")
    args.weight_stride = args.weight_stride or 64
    if sys.platform != "win32" or sys.implementation.name != "cpython" or c.sizeof(HANDLE) != 8:
        parser.error("Use 64-bit CPython on Windows")
    if not 0.01 <= args.interval <= 3600 or not math.isfinite(args.timeout) or args.interval >= args.timeout:
        parser.error("Choose an interval of 0.01 to 3600 seconds shorter than the timeout")
    if not 2 <= args.cycles <= 1_000_000:
        parser.error("Use 2 to 1000000 cycles")
    if args.seconds is not None and (args.mode != "--stress" or not 1 <= args.seconds <= 1_000_000):
        parser.error("--seconds requires --stress and a duration from 1 to 1000000")
    args.seconds = args.seconds or 0
    exe = args.executable.resolve(strict=True)
    if exe.name.lower() != "engine-hardware-recovery.exe" or not exe.is_file():
        parser.error("Expected the standalone engine-hardware-recovery.exe")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Use a fresh output directory")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    command = [str(exe), args.adapter, str(args.output), args.mode, str(args.cycles)]
    if args.seconds:
        command.extend(["--seconds", str(args.seconds)])
    elif args.mode != "--stress":
        command.extend(["--weight-stride", str(args.weight_stride)])
    log = args.output.with_name(args.output.name + ".watch.jsonl")
    print(f"Watchdog log: {log}", flush=True)
    with log.open("x", encoding="utf-8") as file:
        def write(**row):
            print(json.dumps(row), file=file, flush=True)
            if "status" in row:
                print(json.dumps(row), file=sys.stderr, flush=True)

        try:
            return watch(command, args, write)
        except (OSError, subprocess.SubprocessError, KeyboardInterrupt) as error:
            write(status="watch-error", error=str(error) or type(error).__name__)
            return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        print(f"Watchdog failed: {error}", file=sys.stderr)
        sys.exit(2)
