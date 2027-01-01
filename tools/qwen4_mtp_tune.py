"""Resumable single-slot gfx1151 coding experiments. Never installs the candidate."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE / "qwen4_mtp_bench.py"
PARITY = HERE / "qwen4_gpu_parity.py"
PRESET = HERE.parent / "docs/qwen4/native-iq3-xxs-code.json"
DEFAULT = ["graph", "direct", "chain", "hybrid", "adaptive", "suffix", "fused", "head", "project"]


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def score(stderr, repeats):
    rows = [json.loads(line.split(" ", 1)[1]) for line in stderr.splitlines() if line.startswith("CODING_AB ")]
    if not rows or {row["repeat"] for row in rows} != set(range(repeats)):
        raise ValueError("incomplete comparison")
    gains = []
    for row in rows:
        gain, drift = row["decode_vs_faster_control_pct"], row["control_drift_pct"]
        if not math.isfinite(gain) or not math.isfinite(drift) or abs(drift) > 5:
            raise ValueError("unstable controls")
        gains.append(gain)
    return statistics.median(gains)


def combine(winners):
    chosen = set(winners)
    for a, b in (("chain", "hybrid"), ("fused", "head")):
        if a in chosen and b in chosen:
            chosen.remove(a if winners[a] < winners[b] else b)
    return sorted(chosen)


def switches(features):
    return sorted(set(features) | ({"graph"} if {"chain", "hybrid"}.intersection(features) else set()))


def fingerprint(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def main():
    from qwen4_mtp_bench import FEATURES, feature_env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--features", choices=FEATURES, nargs="+", default=DEFAULT)
    parser.add_argument("--project-vocab", type=Path)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo-suite", nargs="+", type=int, choices=[4096, 16384, 32768, 65536, 131072])
    args = parser.parse_args()
    if args.repeat < 1 or args.length < 3 or (args.project_vocab and "project" not in args.features):
        parser.error("invalid length, repeat count or project settings")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TINTERO_QWEN4_", "TINTERO_SPEC_", "QWEN4_"))}
    # All arms use the same hint mode, including non-chain experiments.
    env["TINTERO_QWEN4_PLE_MTP_HINTS"] = "0"
    files = [args.engine, BENCH, PARITY, PRESET, Path(__file__),
             HERE.parent / "data/qwen4-draft/qwen4-code-es-40960.u32"]
    if args.project_vocab:
        files.append(args.project_vocab)
    if args.repo_suite:
        files.extend(sorted((HERE.parent / "src/qwen4").glob("*.*")))
        files.append(HERE.parent / "tests/qwen4_cache_decay_test.cpp")
    shards = sorted(args.model.parent.glob(args.model.name.replace("-00001-of-", "-?????-of-")))
    manifest = dict(engine=str(args.engine.resolve()), model=fingerprint(args.model),
                    shards=[fingerprint(p) for p in shards], features=args.features,
                    lengths=args.repo_suite, output=args.length, repeat=args.repeat, seed=args.seed,
                    host=os.uname().nodename, devices=[env.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")],
                    files={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    state = out / "run.json"
    if state.exists() and json.loads(state.read_text()) != manifest:
        parser.error("different experiment, use a separate output directory")
    if not state.exists() and any(out.iterdir()):
        parser.error("use an empty directory or a matching run")
    atomic(state, manifest)

    def trial(name, features, repeats, seed, check=None):
        path = out / (name + ".json")
        if path.exists():
            return json.loads(path.read_text())
        if check:
            cmd = [sys.executable, str(PARITY), str(args.engine), check]
        else:
            cmd = [sys.executable, str(BENCH), str(args.engine), str(args.model), "--coding-ab",
                   "--length", str(args.length), "--seed", str(seed), "--repeat", str(repeats),
                   "--mtp-features", *switches(features)]
            if args.repo_suite:
                cmd.extend(["--repo-suite", *map(str, args.repo_suite)])
            else:
                cmd.append("--code-suite")
            if args.project_vocab and "project" in features:
                cmd.extend(["--project-vocab", str(args.project_vocab.resolve())])
        print(name, flush=True)
        log = out / (name + ".log")
        with (out / (name + ".jsonl")).open("w") as data, log.open("w") as err:
            status = subprocess.run(cmd, stdout=data, stderr=err, env=env).returncode
        if status < 0:
            raise SystemExit("child interrupted, resume with the same command")
        result = dict(features=features, status=status, command=cmd)
        if status:
            result["error"] = "failed validation or execution, see log"
        elif not check:
            try:
                result["gain"] = score(log.read_text(errors="replace"), repeats)
            except ValueError as exc:
                result["error"] = str(exc)
        atomic(path, result)
        return result

    blocked = set()
    for test, affected in [("resident-mtp-graph", {"graph", "direct", "hybrid", "chain"}),
                           ("halo-suffix", {"suffix"}), ("halo-iq3", {"iq3"})]:
        if affected.intersection(args.features) and trial(test, [], 0, 0, "--" + test)["status"]:
            blocked.update(affected)
    trials = {}
    for key in dict.fromkeys(args.features):
        if key not in blocked:
            trials[key] = trial("single-" + key, [key], args.repeat, args.seed)
    winners = {k: x["gain"] for k, x in trials.items() if x.get("gain", 0) > 0}
    combo = combine(winners)
    if len(combo) > 1:
        trials["combined"] = trial("combined", combo, args.repeat, args.seed)
    finalists = sorted((k for k in trials if trials[k].get("gain", 0) > 0),
                       key=lambda k: trials[k]["gain"], reverse=True)[:3]
    confirmed = {}
    for key in finalists:
        res = trial("confirm-" + key, trials[key]["features"], args.repeat + 1, args.seed + 1)
        if res.get("gain", 0) > 0:
            confirmed[key] = min(res["gain"], trials[key]["gain"])
    best = max(confirmed, key=confirmed.get) if confirmed else None
    report = dict(blocked=sorted(blocked), screening=trials, confirmed_gain_pct=confirmed, best=best)
    atomic(out / "report.json", report)
    if best:
        features = switches(trials[best]["features"])
        preset = json.loads(PRESET.read_text())
        preset.update(backend="hip", exe=str(args.engine.resolve()))
        preset["args"] = ["--model", str(args.model.resolve()), "--max-context", "131072"]
        settings = preset["env"]
        settings.update(feature_env(features, True))
        settings.update(TINTERO_QWEN4_PLE_MTP_HINTS="0", TINTERO_QWEN4_VERIFY_DECODE_MATH="0")
        table = "TINTERO_QWEN4_DRAFT_VOCAB_FILE"
        settings[table] = str(args.project_vocab.resolve() if args.project_vocab and "project" in features
                              else HERE.parent / settings[table])
        atomic(out / "candidate.json", preset)
    print(json.dumps(dict(best=best, confirmed=confirmed, blocked=sorted(blocked))))
    return 0 if any("gain" in result for result in trials.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
