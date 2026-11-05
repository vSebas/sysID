"""Replay the eight saved diversity-benchmark releases; no simulation or fitting."""
import json
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from utils import load_config, replay


def main():
    settings = load_config(Path(__file__).with_name("initial_state_diversity.yaml"))
    output = SCRIPTS / settings["output"]
    noise = settings["observation_seeds"][0]
    print("Open http://localhost:7000/static/ | Ctrl+C advances to the next release.", flush=True)
    for index, case in enumerate(settings["cases"], 1):
        record = json.loads((output / case / f"noise_{noise}" / "metrics.json").read_text())
        dataset = SCRIPTS / record["dataset"]
        config_path = dataset / "config.yaml"
        config = load_config(config_path)
        with np.load(dataset / "train_truth_trajectory.npz") as data:
            trajectory = {key: data[key].copy() for key in ("t", "q")}
        print(f"\n{index}/{len(settings['cases'])}: {case} | saved {config.get('simple_integration', 'native')} trajectory", flush=True)
        print(f"Saved configuration: {config_path}", flush=True)
        replay(trajectory, config["object"]["side"], "simple", config["visualization"])


if __name__ == "__main__":
    main()
