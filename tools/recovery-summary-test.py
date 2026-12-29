"""Replay the watchdog fixtures offline. No graphics device or running child required."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree


Fixture = runpy.run_path(str(Path(__file__).with_name("watch-recovery-test.py")))["Fixture"]
tool = runpy.run_path(str(Path(__file__).with_name("recovery-summary.py")))


class Summary(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.run_dir = root / "probe"
        self.run_dir.mkdir()
        self.out = root / "summary"
        self.log = root / "probe.watch.jsonl"

    def record(self, mode="--stress", cycles=2, samples=21, growing=False):
        run = Fixture(self.run_dir, mode, 48, cycles, 0)
        if cycles == 60:
            run.args.cycles = run.rows[0]["cycles"] = 2
            run.args.seconds = run.rows[0]["seconds"] = 6
            ticks = [row for row in run.rows if "cycleMs" in row]
            for i, row in enumerate(ticks, 1):
                row["maxSubmissionMs"] = i
        if growing:
            for row in run.rows:
                if "memory" in row and row["frame"]:
                    count = row["frame"] // 57
                    report = row["memory"]
                    report["bytes"] += count * 2
                    report["uses"].append(dict(name="Scene edits", heap="device", kind="buffer",
                                               count=count, bytes=count * 2))
        rows = [dict(pid=10, action=mode, interval=1, timeout=100)]
        for i in range(samples):
            rows.append(dict(elapsed=i, commitBytes=i * 100, workingSetBytes=400 - i, handles=10,
                             peakCommitBytes=4000, peakWorkingSetBytes=800))
        rows.append(dict(status="passed", childExit=0, samples=samples, **run.read()))
        self.write(rows)
        return rows

    def write(self, rows):
        self.log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def summary(self):
        result = tool["summarize"](self.run_dir, self.out)
        self.assertEqual(json.loads((self.out / "summary.json").read_text(encoding="utf-8")), result)
        for path in self.out.glob("*.svg"):
            ElementTree.parse(path)
        return result

    def test_timed_soak(self):
        self.record(cycles=60)
        result = self.summary()
        self.assertEqual(result["stressFrames"], 3420)
        self.assertEqual(result["stressSeconds"], 6.06)
        self.assertEqual(result["graphics"]["samples"], 3)  # Returns 1, 2 and 60, also verified at close.
        self.assertEqual(result["graphics"]["liveBytes"]["perHour"], 0)
        self.assertEqual(result["sampledLivePeakCount"], 1)
        self.assertEqual(result["processHighWater"]["peakCommitBytes"], 4000)
        process = result["process"]
        self.assertEqual(process["commitBytes"]["peak"], 2000)
        self.assertEqual(process["commitBytes"]["firstMean"], 300)
        self.assertEqual(process["commitBytes"]["lastMean"], 1900)
        self.assertEqual(process["commitBytes"]["perHour"], 360000)
        self.assertEqual(process["workingSetBytes"]["perHour"], -3600)
        self.assertEqual(process["handles"]["perHour"], 0)
        timing = result["timings"]["maxSubmissionMs"]
        self.assertEqual((timing["p50"], timing["p95"], timing["p99"]), (30, 57, 60))
        self.assertEqual(timing["samplesOver33ms"], 27)
        self.assertEqual(timing["worstSample"], 60)
        self.assertEqual(len(list(self.out.glob("*.svg"))), 3)

    def test_extra_final_checkpoint(self):
        self.record(cycles=4, growing=True)
        result = self.summary()
        graphics = result["graphics"]
        self.assertEqual(graphics["samples"], 3)
        self.assertEqual(graphics["end"], 0.404)
        self.assertEqual(graphics["liveBytes"]["largestRise"], 4)
        self.assertEqual(graphics["liveAllocations"]["delta"], 3)
        self.assertAlmostEqual(graphics["liveAllocations"]["perHour"], 3600 / 0.101)

    def test_recovery_has_no_probe_clock(self):
        self.record("--lose-device", samples=1)
        result = self.summary()
        self.assertEqual(result["watchdog"]["frames"], 41)
        self.assertEqual(result["graphics"]["samples"], 3)
        self.assertIsNone(result["graphics"]["liveBytes"]["perHour"])
        self.assertEqual(result["graphics"]["liveAllocations"]["perCycle"], 0)
        self.assertIsNone(result["process"]["handles"]["perHour"])
        self.assertEqual(result["maxFailedResourceAllocations"], 0)
        self.assertEqual(result["simulatedStagingRefusals"], 1)
        self.assertEqual(result["expectedReadRefusals"], 5)
        self.assertEqual(result["controlledRemovals"], 2)
        self.assertNotIn("cycleMs", result["timings"])
        self.assertEqual(len(list(self.out.glob("*.svg"))), 2)

    def test_fail_closed(self):
        rows = self.record("--recreate")
        for bad in (rows[:-1], rows + rows[-1:], rows[:1] + rows[2:],
                    rows[:-1] + [dict(rows[-1], status="timeout")],
                    rows[:-1] + [dict(rows[-1], frames=1)],
                    rows[:3] + [dict(rows[3], elapsed=0)] + rows[4:]):
            self.write(bad)
            with self.assertRaises(ValueError):
                self.summary()
        self.write(rows)
        (self.run_dir / "control-rest.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "capture"):
            self.summary()
        with (self.run_dir / "manifest.jsonl").open("ab") as manifest:
            manifest.write(b'{"incomplete"')
        with redirect_stderr(StringIO()) as errors:
            self.assertEqual(tool["main"]([str(self.run_dir), str(self.out)]), 2)
        self.assertEqual(json.loads(errors.getvalue())["status"], "incomplete")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
