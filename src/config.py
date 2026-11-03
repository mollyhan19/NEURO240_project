import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False


def load_config():
    """acts_dir is resolved per machine: Drive on Colab, a gitignored local folder otherwise."""
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    acts = cfg["acts_dir_colab"] if IN_COLAB else cfg["acts_dir_local"]
    cfg["acts_dir"] = str(acts if Path(acts).is_absolute() else ROOT / acts)
    return cfg
