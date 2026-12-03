"""Collect and score the five already-submitted studies. Never submits training."""
import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WEIGHT = "published_uherding/weight_only"
HOST = "tomn@phoenix-gw.cs.huji.ac.il"
CLUSTER = "/cs/labs/daphna/tomn/projects"
JOBS = [
    ("equal_mass", "cifar100_equal_mass_20261203", {"accuracy.csv": 100, "one_nn.csv": 400},
     [("geometry_screens.py", "equal_mass")]),
    (WEIGHT, "cifar100_released_weight_only_20261203", {"accuracy.csv": 400, "one_nn.csv": 400},
     [(WEIGHT + "/report.py",), (WEIGHT + "/full_report.py",), (WEIGHT + "/context.py",)]),
    (WEIGHT + "/confirmation", "cifar100_released_weights_fresh_20261203", {"accuracy.csv": 140, "one_nn.csv": 140},
     [(WEIGHT + "/confirmation/score.py",), (WEIGHT + "/context.py",)]),
    ("root_support/pool_confirmation", "cifar100_sqrt_vote_40k_20261203", {"accuracy.csv": 90, "one_nn.csv": 90},
     [("root_support/pool_confirmation/report.py",)]),
    (WEIGHT + "/asymmetric_rates", "cifar100_released_weight_asym_rates_20261203",
     {"new_accuracy.csv": 90, "new_one_nn.csv": 90}, [(WEIGHT + "/asymmetric_rates/score.py",)]),
]


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def complete(data, count):
    records = rows(data)
    if len(records) != count:
        return False
    keys = [k for k in ("method", "condition", "budget", "seed", "pool_seed", "scope", "replicate") if k in records[0]]
    identities = {tuple(r[k] for k in keys) for r in records}
    if len(identities) != count or any(not r.get("annotation_sha256") or not r.get("membership_key") for r in records):
        raise ValueError("Missing annotation or purchase fingerprint, or duplicate source checkpoint")
    return True


def read_export(ssh, folder, filename):
    path = f"{CLUSTER}/{folder}/{filename}"
    proc = subprocess.run([*ssh, f"if test -s {path}; then cat {path}; fi"], capture_output=True, timeout=35)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode().strip() or "SSH failed")
    return proc.stdout


def preserves_checkpoints(old, new):
    previous, current = rows(old), rows(new)
    if not previous:
        return
    keys = [k for k in ("method", "condition", "budget", "seed", "pool_seed", "scope", "replicate")
            if k in previous[0]]
    lookup = {tuple(r[k] for k in keys): r for r in current}
    for r in previous:
        saved = lookup[tuple(r[k] for k in keys)]
        if any(saved[k] != r[k] for k in ("membership_key", "annotation_sha256")):
            raise ValueError("A previously verified observation vector or purchase set changed")
        for metric, tolerance in (("mlp", 1e-7), ("one_nn", .0200001)):
            if r.get(metric) and abs(float(r[metric]) - float(saved[metric])) > tolerance:
                raise ValueError(f"A previously verified {metric} result changed")


def collect(job, ssh):
    local, remote, expected, commands = job
    staged = {}
    for name, count in expected.items():
        dest = HERE / local / name
        if dest.is_file() and complete(dest.read_bytes(), count):
            continue
        raw = read_export(ssh, remote, name)
        if not raw or not complete(raw, count):
            return False
        if dest.is_file():
            preserves_checkpoints(dest.read_bytes(), raw)
        staged[dest] = raw
    if local.endswith("/asymmetric_rates"):
        required = HERE / WEIGHT / "confirmation/accuracy.csv"
        if not required.is_file() or not complete(required.read_bytes(), 140):
            return False
    for dest, raw in staged.items():
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(dest)
    for script, *arguments in commands:
        subprocess.run([sys.executable, str(HERE / script), *arguments], check=True)
    print(f"Verified and scored {local}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Follow existing exports for at most three hours")
    parser.add_argument("--refresh", action="store_true", help="Sync verified tables to the existing local Streamlit app")
    args = parser.parse_args()
    sock = Path(os.environ.get("LAB_SSH_SOCKET", "/tmp/daphna-lab-ssh-502/gateway.sock"))
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    if sock.is_socket():
        ssh += ["-S", str(sock), "-o", "ProxyCommand=false"]
    ssh += [HOST]
    pending = list(JOBS)
    deadline = time.monotonic() + 3 * 3600
    print("Collecting existing exports from", HOST, flush=True)
    while pending:
        previous = len(pending)
        for job in list(pending):
            try:
                if collect(job, ssh):
                    pending.remove(job)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                print(f"{job[0]}: {exc}", file=sys.stderr, flush=True)
        if args.refresh and len(pending) < previous:
            subprocess.run(["bash", str(REPO / "vast_herding_dashboard_20261120/refresh_adaptive_dashboard.sh")], check=True)
        if not pending or not args.wait or time.monotonic() >= deadline:
            break
        time.sleep(55)
    print("Remaining exports:", ", ".join(j[0] for j in pending) or "none", flush=True)


if __name__ == "__main__":
    main()
