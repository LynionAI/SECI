"""Train one published NeuroSECI system with the study settings and chosen EEG channel set."""
import argparse
import json
import os
from pathlib import Path

from seci_data import graph_transformer_model as trainer

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", choices=["eeg", "fmri", "fusion"], required=True)
    parser.add_argument("--eeg-rows", choices=[64, 69], type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261121)
    args = parser.parse_args()
    config = trainer.parse_args(["--feature-cache-dir", str(args.cache),
                                 "--graph-targets-jsonl", str(args.graphs),
                                 "--output-dir", str(args.out), "--modalities", args.system,
                                 "--graph-target-release", "v1"])
    settings = json.loads((HERE / "settings.json").read_bytes())[args.system]
    for key, value in settings.items():
        if not hasattr(config, key):
            raise ValueError(f"Unknown model setting {key}")
        setattr(config, key, value)
    config.seed = args.seed
    load_original = trainer.load_feature_cache

    def load(path):
        features, metadata = load_original(path)
        if path.name == "eeg_features.npz":
            features = trainer.select_eeg_channels(features, args.eeg_rows)
        return features, metadata

    trainer.load_feature_cache = load
    try:
        trainer.run(config)
    finally:
        trainer.load_feature_cache = load_original
    protocol = args.out / "input-protocol.json"
    temporary = protocol.with_suffix(".tmp")
    temporary.write_text(json.dumps({"system": args.system, "eeg_rows": args.eeg_rows,
                                     "seed": args.seed, "training_graph": "v1"}, indent=2) + "\n")
    os.replace(temporary, protocol)


if __name__ == "__main__":
    main()
