"""CPU-only pairing checks for the 016 to 017 zero-prompt ablation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from batch015_report import CODED, L1, L16, LEGACY_METHODS, R3, SHARED, SP, TASKS
from batch016_report import DPCC
import run_batch016_coded as coded
import run_batch016_dpcc as dpcc
import run_batch017 as launcher
from run_data_v2_comparison import read, write
from trcore.config import parse_config


METHODS = (*LEGACY_METHODS, DPCC, CODED)
GPUS = {"7": 3, "2025": 4, "3407": 5, "42": 6}


def commands_016(ref, seed):
    folder = ref / f"seed{seed}"
    commands = {}
    for name in LEGACY_METHODS:
        args = ["python", "-u", str(ref / "runtime/train.py"), "--name", name, "--seed", seed,
                "--split-seed", seed, "--gpu", f"GPU-{GPUS[seed]}", "--tasks", *TASKS,
                "--output-mode", "numeric_expectation", "--save-root", str(folder),
                "--split-manifest", str(folder / "validation_manifest.json"), "--epochs", "100",
                "--no-early-stopping", "--profile-flops", "--prompt-length", "24", "--train-precision", "bf16"]
        if name in (L1, L16):
            args.extend(["--method", "lora1" if name == L1 else "lora16"])
        else:
            args.extend(["--method", "matrix_tr", "--compute", "grouped_uv", "--sharing", "ffn_cross",
                         "--tr-rank", "3" if name == R3 else "4",
                         "--layer-routing", "none" if name == SHARED else "shared_private"])
        commands[name] = args
    commands[DPCC] = dpcc.command(ref, commands[SP])
    commands[CODED] = coded.command(ref, commands[SP])
    return commands


class Batch017ProtocolTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.ref, self.batch = root / "016", root / "017"
        self.plan = dict(reference_batch=str(self.ref), batch_dir=str(self.batch), seeds={})
        self.old = {}
        rows = {"": [], "dpcc": [], "stack_sign": []}
        for seed, gpu in GPUS.items():
            self.plan["seeds"][seed] = dict(gpu=gpu, gpu_uuid=f"GPU-{gpu}", order=list(METHODS))
            for name, cmd in commands_016(self.ref, seed).items():
                self.old[seed, name] = cmd
                cfg, _ = parse_config(cmd[3:])
                source = {DPCC: "dpcc", CODED: "stack_sign"}.get(name, "")
                rows[source].append(dict(seed=int(seed), name=name, config=cfg.to_dict()))
        for source, records in rows.items():
            folder = self.ref / source
            folder.mkdir(parents=True)
            # Matching must use seed and method, independent of JSON record order.
            write(folder / "protocol_checks.json", records[::-1])

    def test_command_only_changes_prompt_and_run_paths(self):
        for (seed, name), old in self.old.items():
            with self.subTest(seed=seed, method=name):
                folder = self.batch / f"seed{seed}"
                original = list(old)
                cmd = launcher.command(old, self.batch, seed)
                self.assertEqual(old, original)
                expected = list(original)
                expected[2] = str(self.batch / "runtime/train.py")
                expected[expected.index("--prompt-length") + 1] = "0"
                expected[expected.index("--save-root") + 1] = str(folder)
                expected[expected.index("--split-manifest") + 1] = str(folder / "validation_manifest.json")
                self.assertEqual(cmd, expected)

    def test_checks_match_all_three_sources_and_cli(self):
        rows = launcher.expected_checks(self.plan)
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(type(r["seed"]) is int for r in rows))
        configs = {(str(r["seed"]), r["name"]): r["config"] for r in rows}
        self.assertEqual(configs.keys(), self.old.keys())
        for (seed, name), old in self.old.items():
            with self.subTest(seed=seed, method=name):
                folder = self.batch / f"seed{seed}"
                previous, _ = parse_config(old[3:])
                expected = dict(previous.to_dict(), prompt_length=0, save_root=str(folder),
                                split_manifest=str(folder / "validation_manifest.json"))
                self.assertEqual(configs[seed, name], expected)
                cmd = launcher.command(old, self.batch, seed)
                cfg, dry = parse_config([*cmd[3:], "--dry-run"])
                self.assertTrue(dry)
                self.assertEqual(cfg.to_dict(), expected)

    def test_rejects_changed_reference_prompt(self):
        cmd = list(self.old["42", SP])
        cmd[cmd.index("--prompt-length") + 1] = "128"
        with self.assertRaises(ValueError):
            launcher.command(cmd, self.batch, "42")
        for source in ("", "dpcc", "stack_sign"):
            path = self.ref / source / "protocol_checks.json"
            rows = read(path)
            rows[0]["config"]["prompt_length"] = 128
            write(path, rows)
            with self.subTest(source=source), self.assertRaises(ValueError):
                launcher.expected_checks(self.plan)
            rows[0]["config"]["prompt_length"] = 24
            write(path, rows)

    def test_rejects_missing_duplicate_or_fp32_reference(self):
        path = self.ref / "dpcc/protocol_checks.json"
        rows = read(path)
        changed = dict(rows[0], config=dict(rows[0]["config"], train_precision="fp32"))
        for error, invalid in (("missing", rows[1:]), ("duplicate", [rows[1], *rows[1:]]),
                               ("extra", [*rows, rows[0]]), ("precision", [changed, *rows[1:]])):
            with self.subTest(error=error), self.assertRaises(ValueError):
                write(path, invalid)
                launcher.expected_checks(self.plan)
