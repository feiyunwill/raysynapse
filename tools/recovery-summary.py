"""Summarize a completed watch-recovery.py run and its adjacent .watch.jsonl log.

The watchdog checked the executable and shaders at run time. This offline reader
replays its event checks and verifies the retained images without requiring the build.
"""
import argparse
from array import array
from collections import defaultdict
import json
import math
from pathlib import Path
import runpy
from statistics import fmean
import sys
from types import SimpleNamespace


watchdog = runpy.run_path(str(Path(__file__).with_name("watch-recovery.py")))
number = watchdog["number"]
cycle_keys = ("cycleMs", "maxSubmissionMs", "maxEditMs", "loadWaitMs")


def columns():
    # Keep only numeric columns for percentiles and plots, never logs or event objects.
    return defaultdict(lambda: array("d"))


def read_watch(path):
    samples = columns()
    peaks = {"peakCommitBytes": 0, "peakWorkingSetBytes": 0}
    action = result = None
    with path.open("rb") as source:
        for line in source:
            if result or not line.endswith(b"\n"):
                raise ValueError("Trailing or truncated watchdog entry")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Invalid watchdog entry")
            if "status" in row:
                result = row
            elif "action" in row and action is None:
                action = row["action"]
            elif "elapsed" in row and action:
                elapsed = samples["elapsed"]
                elapsed.append(number(row, "elapsed", elapsed[-1] if elapsed else 0))
                for key in ("commitBytes", "workingSetBytes", "handles"):
                    samples[key].append(number(row, key))
                for key in peaks:
                    peaks[key] = max(peaks[key], number(row, key))
            else:
                raise ValueError(f"Unexpected watchdog event: {row}")
    if not result or result["status"] != "passed" or result.get("childExit") != 0:
        raise ValueError(f"No successful watchdog completion: {result}")
    if not samples["elapsed"] or result.get("samples") != len(samples["elapsed"]):
        raise ValueError("Missing or inconsistent watchdog samples")
    return action, result, peaks, samples


class Report(watchdog["Evidence"]):
    """Observe the same memory and timing events that the watchdog validates."""
    def __init__(self, source):
        super().__init__(source)
        self.timing = columns()
        self.graphics = columns()
        self.elapsed = array("d")
        self.closes = array("d")
        self.live_peak = self.count_peak = self.retiring_peak = self.failures = 0
        self.simulated = self.reads = self.removals = 0
        self.last_frame = -1

    def expect(self, *required, **fields):
        row = super().expect(*required, **fields)
        if "stage" in row:
            self.cycle = row["cycle"]
        if "setupMs" in row:
            self.setup_frame = self.frame
            self.direct = row["directSkinning"]
        if "closedFrame" in row:
            self.closes.append(row["handles"])
        if "memory" in row:
            report = row["memory"]
            self.live = report["bytes"], sum(use["count"] for use in report["uses"])
            self.live_peak = max(self.live_peak, self.live[0])
            self.count_peak = max(self.count_peak, self.live[1])
            self.failures = max(self.failures, report["failedResourceAllocations"])
            self.live_frame = self.frame
            if self.direct and self.frame > self.setup_frame:
                self.checkpoint(self.cycle)
        if "elapsedMs" in row:
            self.elapsed.append(row["elapsedMs"] / 1000)
            self.retiring_peak = max(self.retiring_peak, row["peakRetiring"])
            if self.live_frame == self.frame:
                self.checkpoint(self.elapsed[-1])
        for key in (*cycle_keys, "setupMs", "submissionMs", "firstSubmissionMs"):
            if key in row:
                self.timing[key].append(number(row, key))
        self.simulated += row.get("simulatedStagingRefusals", 0)
        self.reads += "readRefused" in row
        self.removals += "applicationRemoval" in row
        return row

    def checkpoint(self, at):
        if self.last_frame != self.live_frame:
            self.graphics["at"].append(at)
            self.graphics["liveBytes"].append(self.live[0])
            self.graphics["liveAllocations"].append(self.live[1])
            self.last_frame = self.live_frame

    def replay(self, directory, action, result):
        if action not in ("--stress", "--lose-device", "--recreate"):
            raise ValueError("Unknown workload")
        header = self.expect("cycles", "seconds", action=action, width=640, height=360,
                             samples=1, debug=True, raster=True)
        args = SimpleNamespace(mode=action, cycles=number(header, "cycles", 2),
                               seconds=number(header, "seconds"))
        self.adapter = self.expect("adapter")["adapter"]
        if not isinstance(self.adapter, str) or not self.adapter:
            raise ValueError("Missing hardware adapter")
        inputs = set()
        row = self.expect()
        while "input" in row:
            if row["input"] in inputs or len(row["sha256"]) != 64:
                raise ValueError("Invalid recorded input")
            inputs.add(row["input"])
            row = self.expect()
        if len(inputs) < 3 or row != dict(stage="starting", cycle=0, frame=0):
            raise ValueError("Missing inputs or starting progress")
        if action == "--stress":
            cycles = self.stress(args)
            self.checkpoint(self.elapsed[-1])  # Final return can coincide with a periodic sample.
        else:
            # The header omits stride. Peek through the control to the first direct pose.
            start = self.source.tell()
            stride = (row["weightStride"] for row in map(json.loads, self.source) if "weightStride" in row)
            if next(stride, None) != 64 or (args_stride := next(stride, None)) not in (32, 48, 64):
                raise ValueError("Missing or invalid skin stride")
            args.weight_stride = args_stride
            header["weightStride"] = args_stride
            self.source.seek(start)
            cycles = self.recovery(args)
        self.stage("passed", cycles)
        expected = dict(adapter=self.adapter, cycles=cycles, frames=self.frame, captures=len(self.captures),
                        graphicsPeakBytes=self.peak, uploadPeakBytes=self.upload, readbackPeakBytes=self.readback,
                        maxClosedHandles=self.max_handles)
        if self.source.read(1) or any(result.get(key) != value for key, value in expected.items()):
            raise ValueError("Manifest and final watchdog counters disagree")
        for name, digest in self.captures.items():
            if watchdog["file_hash"](directory / name) != digest:
                raise ValueError(f"Changed capture: {name}")
        return header


def trends(at, values, start=0, cycles=False):
    x = at[start:]
    first = max(1, len(x) // 5)
    centre = fmean(x)
    variance = sum((t - centre) ** 2 for t in x)
    result = dict(samples=len(at), steadySamples=len(x), steadyFrom=x[0], end=x[-1],
                  periodSamples=first, firstPeriodEnd=x[first - 1], lastPeriodStart=x[-first])
    for key, column in values.items():
        y = column[start:]
        mean = fmean(y)
        slope = sum((t - centre) * (v - mean) for t, v in zip(x, y)) / variance if variance else None
        head, tail = fmean(y[:first]), fmean(y[-first:])
        i = max(range(1, len(y)), key=lambda i: y[i] - y[i - 1], default=0)
        result[key] = dict(peak=max(column), steadyMean=mean, steadyPeak=max(y),
                           firstMean=head, lastMean=tail, delta=tail - head,
                           largestRise=max(0, y[i] - y[i - 1]), riseAt=x[i] if y[i] > y[i - 1] else None,
                           perHour=None if cycles or slope is None else slope * 3600)
        if cycles:
            result[key]["perCycle"] = slope
    return result


def distribution(key, values):
    ordered = sorted(values)
    n = len(ordered)
    stats = {f"p{p}": ordered[math.ceil(n * p / 100) - 1] for p in (50, 95, 99)}
    stats.update(samples=n, maximum=ordered[-1], worstSample=values.index(ordered[-1]) + 1)
    if key in ("submissionMs", "maxSubmissionMs"):
        stats["samplesOver33ms"] = sum(t > 33 for t in values)
    return stats


def chart(path, at, values, axis):
    """Plot each series on its own scale, retaining extrema in each small group."""
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{120 * len(values) + 32}">',
           '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13">']
    for row, (label, column) in enumerate(values.items()):
        low, high = min(column), max(column)
        y = 120 * row
        svg.append(f'<text x="20" y="{y + 22}">{label}  [{low:.11g}, {high:.11g}]</text>')
        step = math.ceil(len(at) / 240)
        points = []
        for i in range(0, len(at), step):
            group = range(i, min(i + step, len(at)))
            for j in sorted({min(group, key=column.__getitem__), max(group, key=column.__getitem__),
                             group[0], group[-1]}):
                left = 20 + 760 * (at[j] - at[0]) / (at[-1] - at[0] or 1)
                top = y + 108 - 72 * (column[j] - low) / (high - low or 1)
                points.append(f"{left:.1f},{top:.1f}")
        if len(points) == 1:
            svg.append(f'<circle cx="{left:.1f}" cy="{top:.1f}" r="3" fill="#006a85"/>')
        else:
            svg.append(f'<polyline stroke="#006a85" stroke-width="2" fill="none" points="{" ".join(points)}"/>')
    svg.append(f'<text x="20" y="{120 * len(values) + 18}">{axis}  [{at[0]:g}, {at[-1]:g}]</text></g></svg>')
    path.write_text("\n".join(svg), encoding="utf-8")


def summarize(directory, output):
    directory = directory.absolute()
    log = directory.with_name(directory.name + ".watch.jsonl")
    action, result, peaks, process = read_watch(log)
    with (directory / "manifest.jsonl").open("rb") as source:
        run = Report(source)
        header = run.replay(directory, action, result)
    seconds = process.pop("elapsed")
    at = run.graphics.pop("at")
    stress = action == "--stress"
    graphics_axis = "Stress seconds at completed returns" if stress else "Direct cycle after posing (borrowed = 0)"
    summary = dict(
        watchdog=result, request=header, processHighWater=peaks,
        process=trends(seconds, process, len(seconds) // 10),
        graphics=trends(at, run.graphics, cycles=not stress), graphicsAxis=graphics_axis,
        sampledLivePeakBytes=run.live_peak, sampledLivePeakCount=run.count_peak,
        closedHandles=dict(samples=len(run.closes), first=run.closes[0], last=run.closes[-1], peak=max(run.closes)),
        maxFailedResourceAllocations=run.failures, simulatedStagingRefusals=run.simulated,
        expectedReadRefusals=run.reads, controlledRemovals=run.removals,
        timings={key: distribution(key, values) for key, values in run.timing.items()},
        notes=[
            "The watchdog checked input hashes at completion. Offline replay verifies events and retained images.",
            "Process time is watchdog seconds. Steady excludes the first tenth of process samples.",
            "Graphics counts requested allocations at comparable checkpoints. All-sample peaks also include setup and controls.",
            "First and last periods average the outer fifths of steady samples. Trends fit the steady series by least squares.",
            "Timing percentiles use nearest ranks. Worst samples are one-based. Submission measures CPU draw calls before capture.",
            "Cycle wall times include captures and validation. Maxima describe cycles. Edit includes preparation. Load waits include draws."
        ])
    if stress:
        summary.update(stressSeconds=run.elapsed[-1], stressFrames=result["frames"] - 1,
                       peakRetiringBytes=run.retiring_peak)
    output.mkdir(parents=True)
    chart(output / "process.svg", seconds, process, "Watchdog seconds")
    chart(output / "graphics.svg", at, run.graphics, graphics_axis)
    if stress:
        chart(output / "cycles.svg", run.elapsed, {key: run.timing[key] for key in cycle_keys}, "Stress seconds")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory created by watch-recovery.py")
    parser.add_argument("output", type=Path, help="new directory for summary.json and SVG plots")
    args = parser.parse_args(argv)
    try:
        summary = summarize(args.run, args.output)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as error:
        print(json.dumps(dict(status="incomplete", error=str(error),
                              progress=watchdog["failure_details"](args.run / "manifest.jsonl"))), file=sys.stderr)
        return 2
    print(json.dumps(summary["watchdog"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
