import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

REQUIRED = (
    "checkpoint_path", "checkpoint_url", "checkpoint_sha256",
    "metric_name", "metric_value", "tolerance"
)
TIMEOUT_SECONDS = 120


def load_settings(pyproject: Path = Path("pyproject.toml")) -> dict:
    """Settings live in pyproject.toml under [tool.reproduce]."""
    cfg = tomllib.loads(pyproject.read_text(
        encoding="utf-8"))["tool"]["reproduce"]

    unset = [key for key in REQUIRED if cfg.get(key) in (None, "", "...")]
    if unset:
        sys.exit("pyproject.toml [tool.reproduce] still has placeholders for: "
                 + ", ".join(unset))
    return cfg


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, \
            dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    cfg = load_settings()

    # 1) Download the released checkpoint.
    ckpt = Path(cfg["checkpoint_path"])
    download(cfg["checkpoint_url"], ckpt)

    # 2) Refuse to continue if the file is not exactly the one we released.
    digest = sha256_of(ckpt)
    if digest != cfg["checkpoint_sha256"]:
        sys.exit(f"checkpoint hash mismatch: {digest}")

    # 3) Run the evaluate command exactly as a user would.
    cmd = [sys.executable] + [
        a.replace("{checkpoint}", str(ckpt)).replace(
            "{metrics_out}", "metrics.json")
        for a in cfg["evaluate"]
    ]
    subprocess.run(cmd, check=True)

    # 4) Compare the measured metric with the one claimed in the README.
    got = json.loads(Path("metrics.json").read_text(
        encoding="utf-8"))[cfg["metric_name"]]
    diff = abs(got - cfg["metric_value"])
    print(
        f"measured {got:.4f} claimed {cfg['metric_value']:.4f} diff {diff:.4f}")
    return 0 if diff <= cfg["tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
