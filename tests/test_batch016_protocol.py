"""The 016 training commands are paired one to one with the original five methods of 015."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch015_report import CODED, LEGACY_METHODS as METHODS, SP
import run_batch016 as launcher
from run_data_v2_comparison import write


class Batch016ProtocolTests(unittest.TestCase):
    def test_commands_and_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, batch = root / launcher.base.BATCH.name, root / "016"
            ref.mkdir()
            write(ref / "group_config.json", {})
            original = dict(batch_dir=str(ref), methods=list(METHODS), expected_runs=20,
                            idle_policy={"stable_samples": 2}, seeds={}, child_env={"A": "1"})
            main = []
            for seed, gpu in launcher.base.GPUS.items():
                lane = dict(order=list(METHODS), gpu=gpu, gpu_uuid=f"uuid{gpu}", parents={},
                            commands={}, split_sha256=f"sha{seed}", steps_per_epoch=2482)
                original["seeds"][seed] = lane
                for name in METHODS:
                    cmd = ["python", "-u", "015/train.py", "--name", name, "--seed", seed, "--prompt-length",
                           "128", "--save-root", "old", "--split-manifest", "old.json", "--batch-size", "64",
                           "--gpu", lane["gpu_uuid"]]
                    lane["commands"][name] = cmd
                    cfg = dict(prompt_length=128, seed=int(seed), batch_size=64, name=name)
                    main.append(dict(seed=int(seed), name=name, config=cfg))
            write(ref / "protocol_checks.json", main)
            plan = launcher.make_plan(batch, original, "now", {}, None)
            self.assertEqual(plan["child_env"], original["child_env"])
            self.assertEqual(plan["eval_precision"], "fp32")
            checks = launcher.expected_checks(plan)
            self.assertEqual(len(checks), 20)
            self.assertNotIn(CODED, plan["methods"])
            for row in checks:
                seed, name = str(row["seed"]), row["name"]
                lane = plan["seeds"][seed]
                self.assertEqual(lane["split_sha256"], f"sha{seed}")
                self.assertEqual(lane["gpu"], launcher.base.GPUS[seed])
                self.assertEqual(lane["order"], list(METHODS))
                old = original["seeds"][seed]["commands"][name]
                new = lane["commands"][name]
                self.assertEqual(new[2], str(batch / "runtime/train.py"))
                self.assertEqual(new[-2:], ["--train-precision", "bf16"])
                opts, old_opts = dict(zip(new[3::2], new[4::2])), dict(zip(old[3::2], old[4::2]))
                folder = batch / f"seed{seed}"
                self.assertEqual(opts, {**old_opts, "--train-precision": "bf16", "--prompt-length": "24",
                    "--save-root": str(folder), "--split-manifest": str(folder / "validation_manifest.json")})
                self.assertEqual(row["config"], dict(seed=int(seed), name=name, batch_size=64, train_precision="bf16",
                    prompt_length=24, save_root=str(folder), split_manifest=str(folder / "validation_manifest.json")))
            with self.assertRaises(ValueError):
                launcher.make_plan(batch, dict(original, methods=[*METHODS, CODED], expected_runs=24), "now", {}, None)
            original["seeds"]["7"]["commands"][SP].extend(["--train-precision", "bf16"])
            with self.assertRaises(ValueError):
                launcher.make_plan(batch, original, "now", {}, None)
