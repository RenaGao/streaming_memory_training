"""CPU regression for the 4B diagnostic and controls-only release, including disk and resume."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import final


class Diagnostic(unittest.TestCase):
    def test_predictions(self):
        # A near tie goes to D at full precision, C under archive rounding.
        q = dict(logits=[[1, 2, 3, 3.00001], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
        self.assertEqual(
            final.predictions_4b(q),
            dict(displayed=[3, 3, 2, 1], original=[3, 0, 0, 0], archive_choice=2),
        )

    def test_smoke(self):
        video = "iA_69g87Ilw"
        qs = [dict(id=i, gt=i % 4) for i in range(14)]
        ref = SimpleNamespace(
            Vid=lambda v: SimpleNamespace(nC=2, frames=lambda ks: ks),
            FULL=list(range(8)),
            build_inp=lambda *a: None,
            build_gpu=lambda x: dict(spans=[(0, 1), (1, 2)]),
            vision_all=lambda x: None,
            stream100=lambda *a: ("base", None, None),
        )

        def read(cache, S, k, qs, orders):
            return [dict(q, logits=[[0.0, 1.0, 2.0, 3.0]] * orders) for q in qs]

        mod = SimpleNamespace(
            ref=ref,
            identical=self.assertEqual,
            read=read,
            stream=lambda *a: (a[3], SimpleNamespace(shape=(4, 2, 8)), True),
        )

        def run(stage):
            with patch.object(sys, "argv", ["final.py", "6a", stage, "0"]):
                final.main()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, REV="rev", ACL_OUTPUT=tmp),
            patch.object(final, "OVO", Path(tmp)),
            patch.object(final, "split", return_value=([video], {video: qs})),
            patch.object(final, "checkpoint", return_value="cfg"),
            patch.object(final, "qwen_gpu", return_value=mod) as gpu,
            patch.object(final.torch, "cuda") as cuda,
        ):
            cuda.get_device_name.return_value = "mock"
            cuda.max_memory_allocated.return_value = 0
            (Path(tmp) / "r47_seed_index.json").write_text(json.dumps({video: 1}))
            folder = Path(tmp) / "rev/job6a/smoke"
            gate = folder / "passed.json"
            with self.assertRaisesRegex(SystemExit, "disagreement"):
                run("smoke")
            path = folder / (video + ".json")
            data = json.loads(path.read_text())
            for p in (
                data["control"],
                data["policies"]["rand"],
                data["policies"]["arrival"],
            ):
                self.assertEqual(len(p["answers"]["end"]), 14)
                for q in p["answers"]["end"]:
                    self.assertEqual(q["logits"], [[0.0, 1.0, 2.0, 3.0]] * 4)
                    self.assertEqual(q["predictions"]["original"], [3, 0, 1, 2])
            self.assertFalse(gate.exists())
            with self.assertRaisesRegex(SystemExit, "disagreement"):
                run("smoke")
            with patch.object(
                final, "ARCHIVE_4B", final.digest([(i, 3) for i in range(14)])
            ):
                run("smoke")
            self.assertFalse(gate.exists())
            gate.write_text(json.dumps(data["signature"]))
            with self.assertRaisesRegex(SystemExit, "differs"):
                run("main")
            gpu.assert_called_once_with("6a")
            reviewed = dict(data["signature"], revision="previous")
            for key in ("config", "protocol"):
                with patch.object(final, "REVIEWED_4B", {**reviewed, key: "mismatch"}):
                    with self.assertRaisesRegex(SystemExit, "differs"):
                        run("main")
            with (
                patch.object(final, "REVIEWED_4B", reviewed),
                patch.object(mod, "stream", wraps=mod.stream) as calls,
            ):
                run("main")
                run("main")  # Resume must skip both streams.
                self.assertEqual(
                    [c.args[3] for c in calls.call_args_list], ["rand", "arrival"]
                )
                main = json.loads((folder.parent / "main" / path.name).read_text())
                self.assertEqual(set(main["policies"]), {"rand", "arrival"})
                self.assertIsNone(main["control"])
                self.assertEqual(main["signature"]["reviewed_diagnostic"], "previous")
                self.assertEqual(json.loads(path.read_text()), data)


if __name__ == "__main__":
    unittest.main()
