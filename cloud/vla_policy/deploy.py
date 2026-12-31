"""Create, test or delete the Azure ML endpoint that serves the VLA policy (works on Windows too).

COSTS MONEY: a managed online deployment is billed per instance-hour while it exists, even with no
traffic. Create it for a test window and delete it right after. Never run this automatically.

  python cloud/vla_policy/deploy.py create models/vla_policy     # export_onnx.py output folder
  python cloud/vla_policy/deploy.py test   frame1.jpg frame2.jpg --instruction "drive to the red box"
  python cloud/vla_policy/deploy.py delete
A pre-trained-only model (export_onnx.py --domain covla) also needs --ego-speed <m/s> in the test.

Needs the az CLI with the ml extension (az extension add -n ml), az login, and an Azure ML workspace
(the RouteGuard one by default). Settings come from the environment:
  RG (rg-picar-os), AML_WORKSPACE (mlw-routeguard), AML_ENDPOINT (picar-vla-policy),
  INSTANCE_TYPE (Standard_DS2_v2; try Standard_F2s_v2 on a quota error)
The scoring URI and key are printed for the car's data/secrets.json; the key is never written to a file here.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RG = os.environ.get("RG", "rg-picar-os")
WS = os.environ.get("AML_WORKSPACE", "mlw-routeguard")
EP = os.environ.get("AML_ENDPOINT", "picar-vla-policy")
INSTANCE = os.environ.get("INSTANCE_TYPE", "Standard_DS2_v2")


def az(*args: str, capture: bool = False) -> str:
    exe = shutil.which("az")
    if not exe:
        raise SystemExit("az CLI not found - install it and run: az login; az extension add -n ml")
    cmd = [exe, *args, "--resource-group", RG, "--workspace-name", WS]
    print("+ az " + " ".join(args), flush=True)
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout.strip() if capture else ""


def stage_code(dst: Path) -> None:
    """score.py + the shared preprocessing, as the package layout score.py imports."""
    (dst / "training" / "covla").mkdir(parents=True)
    shutil.copy2(HERE / "score.py", dst / "score.py")
    shutil.copy2(ROOT / "training" / "covla" / "common.py", dst / "training" / "covla" / "common.py")
    (dst / "training" / "__init__.py").write_text("")
    (dst / "training" / "covla" / "__init__.py").write_text("")


def create(model_dir: Path) -> None:
    model_dir = model_dir.resolve()
    for f in ("policy.onnx", "policy_meta.json"):
        if not (model_dir / f).exists():
            raise SystemExit(f"missing {f} in {model_dir} - run training/covla/export_onnx.py first")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "code"
        stage_code(stage)
        exists = subprocess.run([shutil.which("az") or "az", "ml", "online-endpoint", "show", "-n", EP,
                                 "--resource-group", RG, "--workspace-name", WS],
                                capture_output=True, text=True).returncode == 0
        if not exists:
            az("ml", "online-endpoint", "create", "-f", str(HERE / "endpoint.yml"), "--set", f"name={EP}")
        az("ml", "online-deployment", "create", "-f", str(HERE / "deployment.yml"), "--all-traffic",
           "--set", f"endpoint_name={EP}", f"code_configuration.code={stage}", f"model.path={model_dir}",
           f"instance_type={INSTANCE}")
    uri = az("ml", "online-endpoint", "show", "-n", EP, "--query", "scoring_uri", "-o", "tsv", capture=True)
    print(f"\nScoring URI: {uri}")
    print("Key (put it into the car's data/secrets.json, never into the repo):")
    print(f"  az ml online-endpoint get-credentials -g {RG} -w {WS} -n {EP} --query primaryKey -o tsv")
    print(f"Test:   python {Path(__file__).name} test <frame.jpg> --instruction \"...\"")
    print(f"Delete after the test window:   python {Path(__file__).name} delete")


def test(images: list[Path], instruction: str, ultrasonic: float | None, ego_speed: float | None = None) -> None:
    uri = az("ml", "online-endpoint", "show", "-n", EP, "--query", "scoring_uri", "-o", "tsv", capture=True)
    key = az("ml", "online-endpoint", "get-credentials", "-n", EP, "--query", "primaryKey", "-o", "tsv", capture=True)
    body = json.dumps({"images": [base64.b64encode(p.read_bytes()).decode() for p in images],
                       "instruction": instruction, "ultrasonic_cm": ultrasonic, "ego_speed_mps": ego_speed,
                       "request_id": "deploy-test"}).encode()
    req = urllib.request.Request(uri, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        print(json.dumps(json.loads(r.read()), indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create")
    p.add_argument("model_dir", type=Path)
    p = sub.add_parser("test")
    p.add_argument("images", type=Path, nargs="+", help="1-4 JPEG frames, oldest first")
    p.add_argument("--instruction", default="")
    p.add_argument("--ultrasonic", type=float)
    p.add_argument("--ego-speed", type=float, help="m/s, needed by a --domain covla model")
    sub.add_parser("delete")
    args = ap.parse_args(argv)
    if args.cmd == "create":
        create(args.model_dir)
    elif args.cmd == "test":
        test(args.images, args.instruction, args.ultrasonic, args.ego_speed)
    else:
        az("ml", "online-endpoint", "delete", "-n", EP, "--yes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
