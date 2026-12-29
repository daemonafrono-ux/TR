"""Evaluate a new-framework checkpoint without training or overwriting results."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best", help="best or retained checkpoint filename")
    parser.add_argument("--gpu")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from trcore.config import Config
    from trcore.data import Collator, load_data
    from trcore.engine import evaluate, model_fingerprint, seed_everything, select_device, write_json
    from trcore.model import load_model

    config = Config(**json.loads((args.run / "config.json").read_text()))
    if config.method == "small_xgboost":
        args.device, args.gpu = "cpu", None
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    config.device, config.gpu = args.device, args.gpu
    config.validate()
    if model_fingerprint(config) != json.loads((args.run / "backbone_sha256.json").read_text()):
        raise ValueError("Base model files changed since training")
    datasets, _, classes, width = load_data(config, args.run / "validation_manifest.json")
    seed_everything(config.seed)
    index = json.loads((args.run / "checkpoints/index.json").read_text())
    name = index["best"]["file"] if args.checkpoint == "best" else args.checkpoint
    if name not in {row["file"] for row in index["retained"]}:
        raise ValueError("Checkpoint must be a retained entry in checkpoints/index.json")
    state = torch.load(args.run / "checkpoints" / name, map_location="cpu", weights_only=True)
    output = args.run / ("test_" + datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f"))
    if config.method == "small_xgboost":
        from trcore.small_xgb import evaluate_checkpoint
        output.mkdir()
        metrics = evaluate_checkpoint(state, datasets["test"], classes, config, output)
    else:
        model, tokenizer = load_model(config, width)
        device = select_device(config)
        model.to(device)
        model.load_trainable_state(state["parameters"])
        output.mkdir()
        metrics = evaluate(model, datasets["test"], Collator(tokenizer, config), tokenizer, classes, config, device, output)
    write_json(output / "metrics.json", {"checkpoint": name, "tasks": metrics})
    print(json.dumps(metrics, indent=2))
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
