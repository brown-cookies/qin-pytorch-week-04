"""CI check: does the RELEASED checkpoint still reproduce the README number?

Steps: download the released checkpoint -> verify its SHA-256 hash ->
run `evaluate` on the test set -> compare the F1 with the value claimed in
pyproject.toml (within a tolerance). Exit code 0 = ok, 1 = mismatch.
"""
import hashlib
import json
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

# Settings live in pyproject.toml under [tool.reproduce].
cfg = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["reproduce"]

# 1) Download the released checkpoint.
ckpt = Path(cfg["checkpoint_path"])
ckpt.parent.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(cfg["checkpoint_url"], ckpt)

# 2) Refuse to continue if the file is not exactly the one we released.
digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
if digest != "95435a738ef58a3da52dc0fb0513f8a3929658ad2a12939331a393d6d971f2bc":
    sys.exit(f"checkpoint hash mismatch: {digest}")

# 3) Run the evaluate command exactly as a user would.
cmd = [sys.executable] + [
    a.replace("{checkpoint}", str(ckpt)).replace("{metrics_out}", "metrics.json")
    for a in cfg["evaluate"]
]
subprocess.run(cmd, check=True)

# 4) Compare the measured metric with the one claimed in the README.
got = json.loads(Path("metrics.json").read_text())[cfg["metric_name"]]
diff = abs(got - cfg["metric_value"])
print(f"measured {got:.4f} claimed {cfg['metric_value']:.4f} diff {diff:.4f}")
sys.exit(0 if diff <= cfg["tolerance"] else 1)
