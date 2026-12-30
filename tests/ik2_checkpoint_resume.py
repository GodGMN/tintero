r"""GPU regression for cancelling an extension of a committed Inkling Mini prefix.

Run on an idle Linux gfx1201 with the shipped prefill preset. Each call starts a
fresh worker. The input is a JSON list of prompt token IDs or the Mini file
from the offline prompt renderer. The prefix directory is private and temporary.

Example with a synthetic 7,169-token prompt and a fresh output directory:

python3 - <<'EOF' > ids.json
import json
a = [1000 + (53*i + 7*i*i)%8191 for i in range(257)]
print(json.dumps((a*28)[:7168] + a[:1]))
EOF
python3 tests/ik2_checkpoint_resume.py --engine build/tintero \
    --model models/Inkling-2-Mini-IQ4_NL.gguf --tokens ids.json --out result.json

Allow 3 GiB for the archive. Keep the report private. This checks parity with
cold runs on the same build for the final prefill row and eight greedy IDs.

Worker protocol and archive semantics:
- DONE has the mandatory fields through reused, followed by optional
  expert/traffic counters. The parser accepts at least the first nine fields.
- Archive checks compare durable contents after worker exit. They cannot
  detect transient writes. Reading a file updates its LRU time.
- STOP may arrive while the last prefill chunk is already running. The worker
  can still finish that chunk and emit PP with pos == prompt length before
  cancelling. Observed progress is recorded, never asserted as an early-stop
  bound.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path


VOCAB = 200058


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def parse_progress(line):
    fields = line.split()
    check(len(fields) >= 6 and fields[0] == "PP", "invalid prefill progress line")
    try:
        pos, total, used = int(fields[1]), int(fields[2]), int(fields[5])
        ms, tps = float(fields[3]), float(fields[4])
        check(all(math.isfinite(x) and x >= 0 for x in (ms, tps)), "invalid progress counters")
    except ValueError as exc:
        raise RuntimeError("invalid prefill progress line") from exc
    return pos, total, used


def parse_done(line):
    fields = line.split()
    check(len(fields) >= 9 and fields[0] == "DONE", "invalid DONE line")
    try:
        done = {
            "generated": int(fields[1]),
            "prompt": int(fields[2]),
            "prompt_ms": float(fields[3]),
            "decode_ms": float(fields[4]),
            "reason": fields[5],
            "accepted": int(fields[6]),
            "offered": int(fields[7]),
            "reused": int(fields[8]),
            "trailing": fields[9:],
        }
        check(all(math.isfinite(done[k]) and done[k] >= 0 for k in ("prompt_ms", "decode_ms"))
              and 0 <= done["accepted"] <= done["offered"]
              and done["prompt"] > 0 and 0 <= done["reused"] <= done["prompt"]
              and done["generated"] >= 0, "invalid DONE counters")
        check(done["reason"] in ("stop", "length", "cancel"), "invalid DONE reason")
        return done
    except ValueError as exc:
        raise RuntimeError("invalid DONE line") from exc


def exchange(proc, ids, expected, interrupt):
    def send(command):
        print(command, file=proc.stdin, flush=True)

    for line in proc.stdout:
        if line.startswith("READY "):
            fields = line.split()
            check(len(fields) >= 2 and int(fields[1]) == 16384, "wrong context")
            break
    else:
        raise RuntimeError("engine failed before READY")
    send("GEN 8 temperature=0 " + ",".join(map(str, ids)))
    output = []
    sent_at = None
    progress = []
    for line in proc.stdout:
        if line.startswith("PP "):
            pos, total, used = parse_progress(line)
            check(total == len(ids) and used == expected and
                  (progress[-1] if progress else used) < pos <= total, "invalid prefill progress")
            progress.append(pos)
            if interrupt and sent_at is None and pos >= 4096:
                check(pos < total, "cancellation too late")
                send("STOP")
                sent_at = pos
        elif line.startswith("T "):
            fields = line.split()
            check(len(fields) >= 2, "invalid token line")
            try:
                token = int(fields[1])
                check(0 <= token < VOCAB, "invalid Mini token")
                output.append(token)
            except ValueError as exc:
                raise RuntimeError("invalid token line") from exc
        elif line.startswith("ERR "):
            raise RuntimeError("native request failed: " + line.strip())
        elif line.startswith("DONE "):
            done = parse_done(line)
            check(done["generated"] == len(output) and done["prompt"] == len(ids)
                  and done["reused"] == expected, "wrong prompt, completion or reused count")
            check(done["offered"] == 0, "unexpected speculative decoding")
            if interrupt:
                # A STOP can land while the worker is computing the last chunk;
                # that chunk may finish and print PP == prompt length before the
                # worker cancels without publishing or emitting tokens. Assert
                # only cancellation, no output and the archive check; do not
                # claim an upper bound on observed progress.
                check(sent_at is not None and done["reason"] == "cancel" and not output,
                      "STOP failed or late")
            else:
                check(done["reason"] == "length" and len(output) == 8, "expected eight greedy tokens")
                if len(ids) - expected > 1024:
                    check(progress and progress[-1] == len(ids), "incomplete prefill progress")
            send("QUIT")
            return {"n": len(ids), "prompt": prompt_hash(ids), "progress": progress, "stop_at": sent_at,
                    "output": output, "reason": done["reason"], "reused": done["reused"]}
    raise RuntimeError("engine exited before DONE")


def committed(disk):
    """Only completed archives should remain in this private Linux test directory."""
    paths = sorted(disk.iterdir())
    check(all(not p.is_symlink() and p.is_file() and p.suffix == ".bin" for p in paths),
          "unfinished or unexpected archive entry")
    return [{"name": p.name, "size": p.stat().st_size, "sha256": digest(p)} for p in paths]


def logits_hash(path, first_token):
    raw = path.read_bytes()
    check(len(raw) == VOCAB * 4, "wrong Mini logits size")
    values = struct.unpack(f"<{VOCAB}f", raw)
    check(all(map(math.isfinite, values)) and min(values) < values[first_token] == max(values),
          "invalid Mini prefill logits")
    return hashlib.sha256(raw).hexdigest()


def run(args, work, a):
    disk = work / "disk"
    disk.mkdir(mode=0o700)
    disk.chmod(0o700)
    argv = [str(args.engine.resolve()), "--serve", "--model", str(args.model.resolve()),
            "--max-context", "16384", "--chunk", "1024"]
    preset = json.loads(args.preset.read_text())["env"]
    flags = {**preset, "IK2_KV": "fp8", "IK2_PREFIX_STEP": "2048", "IK2_BATCH": "1",
             "IK2_ABLATE_MODE": "off", "IK2_KV_SLABS": "0", "IK2_PAGED_KV": "0",
             "IK2_SERVE_DUMP_LOGITS": "last.f32", "ROCBLAS_USE_HIPBLASLT": "0"}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("TINTERO_", "IK2_", "STRATA_", "MAYA_"))}
    # Keep Mini's expert usage profile out of the user's normal cache.
    env["XDG_CACHE_HOME"] = str(work.resolve() / "cache")
    report = {"binary": digest(args.engine), "model": args.model.name, "flags": flags, "requests": {}}
    logits = work / "last.f32"

    def request(name, ids, reused, cold=False, interrupt=False):
        settings = env | flags
        if cold:
            settings["IK2_PREFIX_STEP"] = "0"
        else:
            # Deliberately omit TINTERO_PREFIX_PERSIST_STEP to test inheritance.
            settings.update(TINTERO_PREFIX_PERSIST_DIR=str(disk), TINTERO_PREFIX_PERSIST_MIB="3072")
        logits.unlink(missing_ok=True)
        with subprocess.Popen(argv, cwd=work, env=settings, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=1) as proc:
            try:
                result = exchange(proc, ids, reused, interrupt)
                proc.communicate(timeout=45)
                check(proc.returncode == 0, "worker quit failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
        if interrupt:
            check(not logits.exists(), "cancellation produced logits")
        else:
            result["logits"] = logits_hash(logits, result["output"][0])
        report["requests"][name] = result
        return result

    b = a.copy()
    b[6400] = next(x for x in a if x != b[6400])
    cold_a = request("cold-a", a, 0, cold=True)
    cold_b = request("cold-b", b, 0, cold=True)
    request("seed", a[:2700], 0)
    report["before"] = committed(disk)
    check(len(report["before"]) == 1 and report["before"][0]["size"] > 0, "missing initial checkpoint")
    request("cancel", a, 2048, interrupt=True)
    report["after_stop"] = committed(disk)
    check(report["before"] == report["after_stop"], "STOP mutated the committed archive")
    recovered = request("recovery", a, 2048)
    report["extended"] = committed(disk)
    check(len(report["extended"]) == 1 and report["extended"][0]["size"] > report["before"][0]["size"],
          "extension was not committed")
    branch = request("branch", b, 6144)
    for cold, warm in ((cold_a, recovered), (cold_b, branch)):
        check(all(cold[k] == warm[k] for k in ("prompt", "output", "logits")), "cold replay mismatch")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("engine", "model", "tokens", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--preset", type=Path, default=Path(__file__).resolve().parents[1]
                        / "docs/inkling2-mini/ik2-mini-gfx1201-prefill.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    data = json.loads(args.tokens.read_text())
    if isinstance(data, dict):
        ids = data["agents"]["ids"]
        check(prompt_hash(ids) == data["agents"]["sha256"], "prompt digest mismatch")
    else:
        ids = data
    check(isinstance(ids, list) and 7168 < len(ids) <= 8192 and
          all(type(i) is int and 0 <= i < VOCAB for i in ids) and len(set(ids)) > 1, "invalid Mini prompt")
    with tempfile.TemporaryDirectory(dir=args.out.parent.resolve()) as tmp:
        report = run(args, Path(tmp), ids)
    with args.out.open("x") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
    print("PASS Mini disk resume after STOP, cold logits and IDs match")


if __name__ == "__main__":
    main()
