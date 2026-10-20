from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
SYSID_DIR = Path(__file__).resolve().parents[1]

def load_config(path=DEFAULT_CONFIG):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    return config

def output_path(value):
    return Path(value)

def save_config(path, values):
    Path(path).write_text(yaml.safe_dump(values, sort_keys=False))
