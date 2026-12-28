"""Small manifest fixtures for the recovery watchdog. No device or process required."""
import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

check = runpy.run_path(str(Path(__file__).with_name("watch-recovery.py")))["check_manifest"]


def read(mode, evidence, *, corrupt=False):
    args = SimpleNamespace(mode=mode, cycles=2, seconds=3600 if mode == "--stress" else 0)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "manifest.jsonl"
        (path.parent / "test.png").write_bytes(b"bad" if corrupt else b"fixture")
        lines = [dict(action=args.mode, cycles=args.cycles, seconds=args.seconds), dict(adapter="test", input="pack"),
                 dict(capture="test.png", sha256=hashlib.sha256(b"fixture").hexdigest()),
                 dict(memory={}, unexpectedErrors=0), *evidence, dict(stage="passed", cycle=2, frame=115)]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return check(path, args)


class Evidence(unittest.TestCase):
    def test_completed_cycles(self):
        rows = [dict(setupMs=3), dict(cycle=1, cycleMs=1, frames=57, elapsedMs=1),
                dict(cycle=2, cycleMs=3599999, frames=57, elapsedMs=3600000)]
        self.assertEqual(read("--stress", rows)["cycles"], 2)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            read("--stress", rows, corrupt=True)
        for missing in (dict(elapsedMs=3599999), dict(cycle=1), dict(frames=56)):
            with self.assertRaises(ValueError):
                read("--stress", rows[:-1] + [{**rows[-1], **missing}])

    def test_recreation_cannot_pass_as_removal(self):
        rows = [dict(interruptedAfterBatch=1, simulatedStagingRefusals=1, retryBatches=2)]
        for i in range(4):
            rows.append(dict(setupMs=2, fileReads=i))
            rows.extend(dict(historyFrames=age) for age in (0, 1, 2, 0, 1, 2))
        self.assertEqual(read("--recreate", rows)["cycles"], 2)
        with self.assertRaisesRegex(ValueError, "device loss"):
            read("--lose-device", rows)
        with self.assertRaisesRegex(ValueError, "Incomplete device"):
            read("--recreate", rows[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete device"):
            read("--recreate", rows[1:])
        self.assertEqual(read("--lose-device", rows + [dict(applicationRemoval={}, editRefused={})] * 2)["cycles"], 2)


if __name__ == "__main__":
    unittest.main()
