"""CPU-only analysis contracts; all temporary files stay in report-assets-500."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_loss import PRIMARY, SCALED, refresh_loss_outputs

ASSETS = Path("/home/qyy569872/rlinf-phyai-repro-20261212/tooling/ppo500-20261214-a1/report-assets-500")
SOURCE = Path("/home/qyy569872/rlinf-phyai-repro-20261212/tooling/ppo500-20261214-a1/results-formal-03/q0_high_precision_500")


def record(step):
    metrics = dict.fromkeys(PRIMARY, 0.0)
    metrics.update({"actor/policy_loss": -0.2, "critic/value_loss": step / 1000,
                    "actor/total_loss": (-0.2 + step / 1000) / 96,
                    "critic/explained_variance": 1 - step / 1000,
                    "actor/grad_norm": float(step),
                    "actor/importance_sampling_clip_fraction": step / 1000,
                    "actor/lr": 5e-6, "critic/lr": 1e-4,
                    "actor/approx_kl": 0.0, "actor/clip_fraction": 0.0})
    return {"completed_update": step, "sampling_weight_step": step - 1,
            "training_metrics": [metrics.copy() for _ in range(4)]}


class AnalyzeLossTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="loss-test-", dir=ASSETS)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.cont, self.out = (self.root / name for name in ("source", "continuation", "output"))
        self.source.mkdir()
        self.cont.mkdir()
        self.rows = [record(step) for step in range(1, 501)]
        self.persist(self.source, self.rows)

    def persist(self, run, rows):
        (run / "updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def analyze(self, cont=None):
        return refresh_loss_outputs(str(self.source), cont, str(self.out))

    def test_source_statistics_csv_png_and_read_only(self):
        path = self.source / "updates.jsonl"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        result = self.analyze()
        self.assertEqual(result["completed_update"], 500)
        self.assertEqual(result["update_count"], 500)
        self.assertEqual(result["rank_samples_per_update"], 1)
        self.assertEqual(result["last_10"]["count"], 10)
        self.assertEqual(result["last_50"]["start_update"], 451)
        self.assertAlmostEqual(result["last_10"]["metrics"]["actor/grad_norm"]["mean"], 495.5)
        self.assertEqual(len(result["ten_step_overviews"]), 50)
        self.assertIsNone(result["restart_boundary"])
        self.assertLess(result["scaling_relation"]["max_abs_residual"], 1e-12)
        self.assertTrue(any("rises" in warning for warning in result["warnings"]))
        self.assertTrue(any("falls" in warning for warning in result["warnings"]))
        json.dumps(result, allow_nan=False)
        with (self.out / "loss.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 500)
        self.assertEqual(int(rows[0]["rolling_samples"]), 1)
        self.assertEqual(int(rows[23]["rolling_samples"]), 24)
        self.assertEqual(int(rows[24]["rolling_samples"]), 25)
        self.assertAlmostEqual(float(rows[24]["ma25:actor/grad_norm"]), 13)
        self.assertIn(SCALED, rows[0])
        from PIL import Image
        with Image.open(self.out / "loss.png") as image:
            image.load()
            self.assertGreater(image.width, 1000)
            self.assertGreater(image.height, 1000)
            self.assertGreater(len(image.getcolors(image.width * image.height)), 100)
        self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_continuation_refresh_and_short_restart_window(self):
        self.persist(self.cont, [record(501)])
        source_bytes = (self.source / "updates.jsonl").read_bytes()
        first = self.analyze(self.cont)
        self.assertEqual(first["restart_boundary"], 500)
        self.assertEqual(first["completed_update"], 501)
        self.assertEqual(first["rolling_last_count"], 1)
        self.assertEqual(first["last_10"]["count"], 1)
        self.assertEqual(first["last_50"]["count"], 1)
        self.assertEqual(first["last_50"]["start_update"], 501)
        self.assertEqual(first["last_50_trends"], {})
        self.persist(self.cont, [record(step) for step in range(501, 527)])
        second = self.analyze(str(self.cont))
        self.assertEqual(second["completed_update"], 526)
        self.assertEqual(second["rolling_last_count"], 25)
        self.assertEqual(second["last_10"]["count"], 10)
        self.assertEqual(second["last_10"]["start_update"], 517)
        self.assertEqual(second["last_50"]["count"], 26)
        self.assertEqual(second["last_50"]["start_update"], 501)
        self.assertAlmostEqual(second["last_50"]["metrics"]["actor/grad_norm"]["mean"], 513.5)
        self.assertEqual(second["last_50_trends"], {})
        self.assertTrue(any("two complete 25-update blocks" in warning for warning in second["warnings"]))
        self.assertEqual(source_bytes, (self.source / "updates.jsonl").read_bytes())
        with (self.out / "loss.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[500]["ma25:actor/grad_norm"], "501.0")
        self.assertEqual(rows[501]["rolling_samples"], "2")

    def test_source_exact_length_and_continuity(self):
        for rows in (self.rows[:-1], self.rows + [record(501)],
                     self.rows[:20] + self.rows[21:],
                     self.rows[:20] + [self.rows[19]] + self.rows[21:],
                     [self.rows[1], self.rows[0]] + self.rows[2:]):
            with self.subTest(length=len(rows)):
                self.persist(self.source, rows)
                with self.assertRaises(ValueError):
                    self.analyze()
        self.assertFalse(self.out.exists())

    def test_continuation_must_start_501_and_remain_contiguous(self):
        for steps in ((500,), (502,), (501, 503), (501, 501), (502, 501)):
            with self.subTest(steps=steps):
                self.persist(self.cont, [record(step) for step in steps])
                with self.assertRaises(ValueError):
                    self.analyze(self.cont)

    def test_empty_continuation_is_explicit(self):
        self.persist(self.cont, [])
        self.out = self.cont / "loss_assets"
        result = self.analyze(self.cont)
        self.assertEqual(result["completed_update"], 500)
        self.assertEqual(result["all"]["count"], 500)
        self.assertEqual(result["last_50_trends"], {})
        for name in ("last_10", "last_50"):
            self.assertEqual(result[name]["count"], 0)
            self.assertIsNone(result[name]["start_update"])
            self.assertIsNone(result[name]["end_update"])
            self.assertEqual(result[name]["metrics"], {})
        self.assertTrue(any("empty" in warning and "no new updates" in warning for warning in result["warnings"]))
        with (self.out / "loss.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 500)
        self.assertEqual(rows[-1]["completed_update"], "500")
        from PIL import Image
        with Image.open(self.out / "loss.png") as image:
            image.verify()
        json.dumps(result, allow_nan=False)

    def test_nonfinite_any_rank_or_extra_metric_and_scaled_overflow(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for rank in (0, 3):
                with self.subTest(value=value, rank=rank):
                    rows = [record(step) for step in range(1, 501)]
                    rows[0]["training_metrics"][rank]["diagnostic"] = value
                    for other in rows[0]["training_metrics"]:
                        other.setdefault("diagnostic", 0.0)
                    self.persist(self.source, rows)
                    with self.assertRaises(ValueError):
                        self.analyze()
        rows = [record(step) for step in range(1, 501)]
        for metric in rows[0]["training_metrics"]:
            metric["actor/total_loss"] = 1e308
        self.persist(self.source, rows)
        with self.assertRaises(ValueError):
            self.analyze()

    def test_rank_count_keys_and_values_must_match(self):
        for mode in ("count", "key", "value", "type"):
            rows = [record(step) for step in range(1, 501)]
            ranks = rows[0]["training_metrics"]
            if mode == "count":
                ranks.pop()
            elif mode == "key":
                ranks[3].pop("critic/value_loss")
            elif mode == "value":
                ranks[2]["actor/policy_loss"] = 3.0
            else:
                ranks[2]["actor/grad_norm"] = "1.0"
            self.persist(self.source, rows)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.analyze()

    def test_missing_partial_json_and_invalid_step(self):
        self.persist(self.source, self.rows)
        with (self.source / "updates.jsonl").open("a") as stream:
            stream.write('{"completed_update":')
        with self.assertRaisesRegex(ValueError, "invalid/incomplete"):
            self.analyze()
        for value in (True, 1.0, "1"):
            rows = [record(step) for step in range(1, 501)]
            rows[0]["completed_update"] = value
            self.persist(self.source, rows)
            with self.assertRaises(ValueError):
                self.analyze()
        (self.source / "updates.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            self.analyze()

    def test_sampling_version_and_output_cannot_touch_source(self):
        self.rows[0]["sampling_weight_step"] = 1
        self.persist(self.source, self.rows)
        with self.assertRaisesRegex(ValueError, "sampling weight"):
            self.analyze()
        with self.assertRaisesRegex(ValueError, "outside"):
            refresh_loss_outputs(self.source, None, self.source / "assets")
        self.persist(self.source, [record(step) for step in range(1, 501)])
        with self.assertRaisesRegex(ValueError, "differ"):
            self.analyze(self.source)

    def test_production_source_and_runner_loss_assets_integration(self):
        source_bytes = (SOURCE / "updates.jsonl").read_bytes()
        production_rows = [json.loads(line) for line in source_bytes.splitlines()]
        self.assertEqual(len(production_rows), 500)
        # Synthetic new updates retain the full production ledger schema.
        extra = production_rows[-50:]
        for step, row in enumerate(extra, 501):
            row.update(completed_update=step, sampling_weight_step=step - 1)
            metrics = record(step)["training_metrics"]
            for rank, values in enumerate(row["training_metrics"]):
                values.update(metrics[rank])
            for actor in row["actor_trajectories"]:
                actor["step"] = step - 1
                actor["summary"]["weight_version"] = step - 1
            for environment in row["env_trajectories"]:
                environment["step"] = step - 1
            for state in row["optimizer_states"]:
                state.update(completed=step, step=step - 1, scheduler_last_epoch=step,
                             restored_baseline=500, local_completed=step - 500,
                             attempts=step - 500, training_attempts=step - 500)
                adam = state["adam_step_range"]
                adam.update(min=step, max=step, distribution={str(step): adam["count"]})
        out = self.cont / "loss_assets"
        for count in (10, 50):
            with self.subTest(new_updates=count):
                self.persist(self.cont, extra[:count])
                continuation_bytes = (self.cont / "updates.jsonl").read_bytes()
                result = refresh_loss_outputs(str(SOURCE), str(self.cont), str(out))
                self.assertEqual(result["completed_update"], 500 + count)
                self.assertEqual(result["update_count"], 500 + count)
                self.assertEqual(result["all"]["count"], 500 + count)
                self.assertEqual(result["all"]["start_update"], 1)
                self.assertEqual(result["all"]["end_update"], 500 + count)
                self.assertEqual(result["last_10"]["count"], 10)
                self.assertEqual(result["last_10"]["start_update"], 491 + count)
                self.assertEqual(result["last_50"]["count"], count)
                self.assertEqual(result["last_50"]["start_update"], 501)
                self.assertEqual(result["last_50"]["end_update"], 500 + count)
                self.assertEqual(result["inputs"][0]["sha256"], hashlib.sha256(source_bytes).hexdigest())
                self.assertEqual(result["inputs"][1]["sha256"], hashlib.sha256(continuation_bytes).hexdigest())
                if count == 10:
                    self.assertAlmostEqual(result["last_50"]["metrics"]["actor/grad_norm"]["mean"], 505.5)
                    self.assertEqual(result["last_50_trends"], {})
                    self.assertTrue(any("only 10 continuation updates" in warning for warning in result["warnings"]))
                else:
                    trend = result["last_50_trends"]["actor/grad_norm"]
                    self.assertEqual(trend, {"previous_25_mean": 513.0, "recent_25_mean": 538.0, "delta": 25.0})
                self.assertFalse({"kind", "completed_updates"} & result.keys())

                def event(kind, **fields):
                    return dict(kind=kind, completed_updates=500 + count, **fields)

                event_row = event("loss_trend", **result)
                self.assertEqual(json.loads(json.dumps(event_row, allow_nan=False))["kind"], "loss_trend")
                self.assertEqual(json.loads((out / "loss_summary.json").read_text()), result)
                self.assertEqual(result["outputs"]["plot"], str(out / "loss.png"))
                from PIL import Image
                with Image.open(out / "loss.png") as image:
                    image.verify()
                with (out / "loss.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([int(row["completed_update"]) for row in rows], list(range(1, 501 + count)))
                self.assertEqual(rows[500]["rolling_samples"], "1")
                self.assertEqual(rows[-1]["rolling_samples"], str(min(25, count)))
                self.assertEqual(source_bytes, (SOURCE / "updates.jsonl").read_bytes())
                self.assertEqual(continuation_bytes, (self.cont / "updates.jsonl").read_bytes())

    def test_trend_requires_fifty_new_updates_and_slides_within_segment(self):
        for count in (25, 49, 75):
            with self.subTest(new_updates=count):
                self.persist(self.cont, [record(step) for step in range(501, 501 + count)])
                result = self.analyze(self.cont)
                self.assertEqual(result["last_50"]["count"], min(count, 50))
                self.assertEqual(result["last_50"]["start_update"], max(501, 451 + count))
                if count < 50:
                    self.assertEqual(result["last_50_trends"], {})
                    self.assertTrue(any("two complete 25-update blocks" in warning for warning in result["warnings"]))
                else:
                    self.assertEqual(result["last_50_trends"]["actor/grad_norm"],
                                     {"previous_25_mean": 538.0, "recent_25_mean": 563.0, "delta": 25.0})

    def test_output_overlap_and_only_loss_assets_child_allowed(self):
        self.persist(self.cont, [record(501)])
        source_bytes = (self.source / "updates.jsonl").read_bytes()
        continuation_bytes = (self.cont / "updates.jsonl").read_bytes()
        for out in (self.source, self.source / "loss_assets", self.root,
                    self.cont, self.cont / "updates.jsonl", self.cont / "updates.jsonl" / "nested",
                    self.cont / "assets", self.cont / "loss_assets" / "nested"):
            with self.subTest(output=out), self.assertRaises(ValueError):
                refresh_loss_outputs(self.source, self.cont, out)
        alias = self.root / "output_alias"
        for target in (self.source, self.cont, self.cont / "updates.jsonl"):
            alias.symlink_to(target)
            with self.subTest(symlink_target=target), self.assertRaises(ValueError):
                refresh_loss_outputs(self.source, self.cont, alias)
            alias.unlink()
        self.assertEqual(source_bytes, (self.source / "updates.jsonl").read_bytes())
        self.assertEqual(continuation_bytes, (self.cont / "updates.jsonl").read_bytes())
        self.assertFalse((self.cont / "loss_assets").exists())

    def test_resolved_ledger_cannot_overlap_output(self):
        self.out.mkdir()
        self.persist(self.out, [record(501)])
        ledger = self.out / "updates.jsonl"
        self.cont.joinpath("updates.jsonl").symlink_to(ledger)
        before = ledger.read_bytes()
        for out in (self.out, ledger, ledger / "nested"):
            with self.subTest(output=out), self.assertRaisesRegex(ValueError, "ledger"):
                refresh_loss_outputs(self.source, self.cont, out)
        self.assertEqual(before, ledger.read_bytes())
        self.assertFalse((self.out / "loss.csv").exists())

    def test_owned_output_symlinks_cannot_overwrite_inputs(self):
        self.persist(self.cont, [record(501)])
        out = self.cont / "loss_assets"
        out.mkdir()
        ledger = self.source / "updates.jsonl"
        before = ledger.read_bytes()
        for name in ("loss.csv", "loss.png", "loss_summary.json", ".mplconfig"):
            destination = out / name
            destination.symlink_to(self.source if name == ".mplconfig" else ledger)
            with self.subTest(output=name), self.assertRaisesRegex(ValueError, "symlinks"):
                refresh_loss_outputs(self.source, self.cont, out)
            destination.unlink()
        self.assertEqual(before, ledger.read_bytes())
        self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
