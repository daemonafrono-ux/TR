"""Command-line entry; no training or model import happens under --dry-run."""

import json
import os
from pathlib import Path
import sys
import traceback

from trcore.config import SERIES_ONLY, parse_config


def main():
    config, dry_run = parse_config()
    if config.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
    if config.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if dry_run:
        print(json.dumps(config.to_dict(), indent=2))
        model_files = [] if config.method in SERIES_ONLY else [Path(config.model_path) / "config.json"]
        missing = [str(path) for path in model_files +
                   [Path(config.data_root) / task / name for task in config.tasks
                    for name in ("x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy")]
                   if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing assets: {missing}")
        print("DRY RUN: configuration/assets checked. No model loaded, GPU used, run directory created or training started.")
        return
    from trcore.engine import Tee, new_run, snapshot, train, write_json

    run = new_run(config)
    write_json(run / "config.json", config.to_dict())
    write_json(run / "command.json", {"argv": sys.argv, "cwd": os.getcwd()})
    snapshot(run)
    stdout, stderr = sys.stdout, sys.stderr
    with (run / "train.log").open("w", encoding="utf-8") as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            print(f"Run directory: {run.resolve()}", flush=True)
            train(config, run)
        except BaseException as error:
            write_json(run / "failure.json", {"type": type(error).__name__, "message": str(error)})
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr


if __name__ == "__main__":
    main()
