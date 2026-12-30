"""HIP integration regression for opt-in Mini batch prefixes on a single gfx1201.

Run with --engine, --baseline, --model and --tokenizer. Uses the shipped
prefill preset, four RIDs and a disposable operator-owned allowlist.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024
MIB = 1 << 20
EXPECTED_RIDS = {
    10, 11, 12, 13, 20, 21, 22, 23, 30, 40, 50, 51, 52, 53, 60, 70, 80,
    91, 101, 102, 103, 104,
}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def encode(ids):
    return ",".join(map(str, ids))


def examples(tokenizer):
    sys.path.insert(0, str(ROOT / "tools"))
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_dir(tokenizer)
    dossier = tok.encode(
        "".join(f"Item {i}. Return the item's number in words.\n" for i in range(600))
    )
    require(len(dossier) >= 4096, "short test fixture")
    # Two distinct authorized branches, plus a one-token edit outside both.
    odd = dossier[: 3 * CHUNK]
    even = dossier[: 4 * CHUNK]
    even[2 * CHUNK] = (even[2 * CHUNK] + 1) % 512
    edit = [odd[0] ^ 1] + odd[1:]
    tails = [
        tok.encode(f"\nRead only item {n}. Answer in one sentence.\n")
        for n in range(200, 204)
    ]
    require(len({tuple(t) for t in tails}) == len(tails), "duplicate test suffixes")
    cohort = [odd + t for t in tails]
    plans = [
        ("first", cohort, 20, [0, 3072, 3072, 3072]),
        ("again", list(reversed(cohort)), 20, [3072] * 4),
        ("edit", [edit + tails[1]], 16, [0]),
        ("seed", [even], 0, [0]),
        ("read", [even + t for t in tails], 20, [4096] * 4),
        ("exact", [even], 10, [0]),
        ("cancel", [even + tails[0]], 24, [4096]),
        ("recover", [even + tails[0]], 20, [4096]),
    ]
    return [odd, even], plans


def receive(pipe, lines):
    for line in pipe:
        lines.put(line.split())
    lines.put(None)


def interrupt(proc, take, plans, expected):
    """Test duplicate admission, sequential RID reuse and QUIT while four readers are live."""
    cold = next(prompts[0] for name, prompts, _, _ in plans if name == "edit")
    hot = next(prompts for name, prompts, _, _ in plans if name == "read")
    send = proc.stdin
    print(f"GEN 64 rid=91 temperature=0 {encode(cold)}", file=send, flush=True)
    first = take()
    require(
        first[:2] == ["PP", "91"] and 0 < int(first[2]) <= len(cold)
        and int(first[3]) == len(cold) and int(first[6]) == 0,
        "expected ongoing cold prefill",
    )
    print("GEN 2 rid=91 1,2,3\nSTOP 91", file=send, flush=True)
    rejected = False
    emitted = 0
    while True:
        line = take()
        require(line[1] == "91", "foreign request")
        if line[0] == "ERR":
            require(not rejected and "duplicate" in line, "duplicate was accepted")
            rejected = True
        elif line[0] == "T":
            # A token may already be in the pipe when the server reads STOP.
            emitted += 1
        elif line[0] == "DONE":
            require(
                rejected and line[6] == "cancel" and int(line[2]) == emitted
                and int(line[3]) == len(cold) and int(line[9]) == 0,
                "lost duplicate rejection, STOP or accounting",
            )
            break
        else:
            require(
                line[0] == "PP" and int(line[3]) == len(cold)
                and int(line[6]) == 0,
                "unrelated output after STOP",
            )
    print(f"GEN 20 rid=91 temperature=0 {encode(hot[0])}", file=send, flush=True)
    reply = []
    announced = False
    while True:
        line = take()
        require(line[1] == "91", "late completion")
        if line[0] == "PP":
            require(
                not announced and int(line[6]) == 4096
                and int(line[3]) == len(hot[0]) and int(line[2]) > 4096,
                "bad re-entry prefill",
            )
            announced = True
        elif line[0] == "T":
            require(announced, "token before prefill")
            reply.append(int(line[2]))
        elif line[0] == "DONE":
            require(announced and int(line[9]) == 4096 and reply == expected,
                    "stale RID generation")
            require(
                int(line[2]) == len(reply) and int(line[3]) == len(hot[0]),
                "lost token accounting",
            )
            require(
                line[6] in ("length", "stop")
                and (line[6] != "length" or len(reply) == 20)
                and len(reply) <= 20,
                "wrong re-entry reason",
            )
            break
        else:
            raise AssertionError("bad re-entry")
    readers = set(range(101, 105))
    pending = set(readers)
    reader_prompts = dict(zip(sorted(readers), hot, strict=True))
    for rid in sorted(readers):
        print(
            f"GEN 128 rid={rid} temperature=0 {encode(reader_prompts[rid])}",
            file=send,
            flush=True,
        )
    announced = set()
    while pending:
        line = take()
        require(line[0] in ("PP", "T"), "reader finished before QUIT")
        rid = int(line[1])
        require(rid in readers, "foreign reader")
        if line[0] == "PP":
            require(
                rid not in announced and int(line[6]) == 4096
                and int(line[3]) == len(reader_prompts[rid]) and int(line[2]) > 4096,
                "bad reader prefill",
            )
            announced.add(rid)
        else:
            require(rid in announced, "token before prefill")
            pending.discard(rid)


def check_shutdown(lines, shared):
    # A reader might have completed after we saw the fourth first token
    # but before the scheduler received QUIT. Drain stdout through EOF.
    while (line := lines.get(timeout=5)) is not None:
        require(
            shared and len(line) == 3 and line[0] == "T" and 101 <= int(line[1]) <= 104,
            "unexpected reply during shutdown",
        )


def requests(proc, lines, plans, shared):
    def take():
        line = lines.get(timeout=180)
        require(line is not None, f"early exit {proc.poll()}")
        return line or [""]

    while (line := take())[0] != "READY":
        pass
    require(line[1] == "8192" and "multi=4" in line, "wrong worker")
    if shared:
        # A request does not gain access to an image prefix by naming it.
        print("GENI 1 rid=99 absent.ppm 1,2,3", file=proc.stdin, flush=True)
        require(take()[:2] == ["ERR", "99"], "accepted image")
    outputs = {}
    for batch, (name, prompts, limit, hits) in enumerate(plans, 1):
        ids = [10 * batch + i for i in range(len(prompts))]
        pending = set(ids)
        stopped = False
        for rid, prompt in zip(ids, prompts, strict=True):
            outputs[rid] = []
            print(
                f"GEN {limit} rid={rid} temperature=0 {encode(prompt)}",
                file=proc.stdin,
                flush=True,
            )
        while pending:
            line = take()
            require(line[0] in ("PP", "T", "DONE"), f"unexpected reply {line[:4]}")
            rid = int(line[1])
            require(rid in pending, "stale RID")
            index = ids.index(rid)
            reused = hits[index] if shared else 0
            if line[0] == "PP":
                require(
                    int(line[6]) == reused and int(line[2]) > reused
                    and int(line[3]) == len(prompts[index]),
                    f"wrong PP {name}",
                )
                if name == "cancel" and not stopped:
                    print(f"STOP {rid}", file=proc.stdin, flush=True)
                    stopped = True
            elif line[0] == "T":
                outputs[rid].append(int(line[2]))
            else:
                require(
                    int(line[2]) == len(outputs[rid])
                    and int(line[3]) == len(prompts[index])
                    and int(line[9]) == reused,
                    f"bad DONE {name} {line}",
                )
                require(
                    line[6] == ("cancel" if stopped else "length")
                    or (not stopped and line[6] == "stop"),
                    f"wrong stop {line}",
                )
                require(int(line[2]) <= limit, "overlong generation")
                if line[6] == "length":
                    require(int(line[2]) == limit, "short generation")
                pending.remove(rid)
        if name == "cancel":
            require(stopped, "no STOP")
            outputs.pop(ids[0])  # arrival timing can change the number already emitted
    if shared:
        interrupt(proc, take, plans, outputs[80])
    print("QUIT", file=proc.stdin, flush=True)
    require(proc.wait(timeout=45) == 0, "bad exit")
    check_shutdown(lines, shared)
    return outputs


def expected_restore(rid, repeat):
    if 11 <= rid <= 13 or 20 <= rid <= 23:
        return 3 * CHUNK
    if (50 <= rid <= 53 or rid in (70, 80) or rid >= 101 or (rid == 91 and repeat)):
        return 4 * CHUNK
    return 0


def trace(log, mode):
    """Check all four slots from admission through release, including RID reuse."""
    require(mode in ("copy", "share"), "unknown mode")
    events = []
    for line in log.splitlines():
        if line.startswith("ik2 batch prefix: "):
            parts = line.split()[3:]
            e = dict(t.split("=", 1) for t in parts)
            require(len(e) == len(parts), "duplicate field")
            events.append(e)
    tickets, live, seen = {}, {}, {}
    borrowed, saved = set(), []
    allocated = set()
    expected_saves = [(10, 3 * CHUNK), (40, 4 * CHUNK)]
    stamp = last = binds = 0
    readers_together = False
    for e in events:
        event = e["event"]
        rid, slot, serial = int(e["rid"]), int(e["slot"]), int(e["serial"])
        require(0 <= slot < 4 and rid in EXPECTED_RIDS, "unexpected worker")
        if event == "admit":
            require(slot not in tickets, "occupied slot")
            require(all(owner != rid for owner, _ in tickets.values()), "duplicate live RID")
            require(serial > last, "stale lease")
            tickets[slot] = (rid, serial)
            last = serial
        else:
            require(tickets.get(slot) == (rid, serial), "wrong owner or lease")
        require(0 <= int(e["host"]) <= 768 * MIB, "host budget exceeded")
        require(int(e["evictions"]) == int(e["expired"]) == 0, "unexpected checkpoint loss")
        if event == "bind":
            require(slot not in live, "binding without release")
            pos = int(e["pos"])
            require(pos == expected_restore(rid, rid in seen), "wrong restored prefix")
            if pos:
                require(any(cut == pos for _, cut in saved), "restore before save")
                borrowed.add(slot)
            pages = [int(x) for x in e["pages"].split(",")]
            require(len(pages) == len(set(pages)), "duplicate within a slot")
            require(pages and min(pages) > 0, "invalid page")
            # The 3072-token branch and the 4096-token seed fit two pages.
            # Generating beyond 4096 needs a third, private page.
            short = rid <= 40 or (rid == 91 and not pos)
            require(len(pages) == (2 if short else 3), "wrong reservation size")
            aliases = int(e["aliases"])
            shared = {p for group in live.values() for p in group}
            require(0 <= aliases < len(pages) and aliases * 2 * CHUNK <= pos, "wrong alias count")
            require(mode == "share" or not aliases, "wrong alias count")
            private = set(pages[aliases:])
            require(not private & shared, "tail alias")
            # Pool addresses can be recycled, but each allocation gets a fresh serial.
            require(not private & allocated, "retired page")
            allocated.update(private)
            # A different offset in a live page table may be another reader's tail.
            for index in range(aliases):
                require(any(index < len(group) - 1 and group[index] == pages[index]
                            for group in live.values()), "different allocations")
            live[slot] = pages
            seen[rid] = (pages, int(e["cow"]), aliases)
            binds += 1
            if {tickets[s][0] for s in live} == {101, 102, 103, 104}:
                readers_together = int(e["readers"]) == 4
        elif event == "release":
            require(slot in live, "release without binding")
            del live[slot], tickets[slot]
        elif event == "save":
            require(slot in live, "save without binding")
            pos = int(e["pos"])
            require((rid, pos) in expected_saves, "unexpected saved prefixes")
            saved.append((rid, pos))
        else:
            # This scenario stops only bound requests, after their first PP.
            require(event == "admit", "unexpected lifecycle event")
        # Native release receipts count readers before dropping the ticket but
        # account device bytes after excluding the outgoing binding.
        require(int(e["readers"]) == len(borrowed), "reader accounting")
        if event == "release":
            borrowed.discard(slot)
        used = {p for group in live.values() for p in group}
        require(int(e["device"]) == len(used) * 32 * MIB, "page accounting")
        fence = int(e["fence"])
        require(fence >= stamp if event == "admit" else fence > stamp, "missing synchronization")
        stamp = fence
    require(
        not tickets and not live and set(seen) == EXPECTED_RIDS and binds == len(EXPECTED_RIDS) + 1,
        "leaked or missing binding",
    )
    require(sum(int(e["rid"]) == 91 and e["event"] == "bind" for e in events) == 2,
            "wrong RID reuse count")
    require(readers_together, "missing concurrent readers")
    require(saved == expected_saves, "unexpected saved prefixes")
    for start, n in ((10, 1), (20, 1), (50, 2), (101, 2)):
        for i in range(4):
            pages, cow, aliases = seen[start + i]
            use = mode == "share" and i > 0
            require(aliases == (n if use else 0), "wrong alias count")
            require(
                cow == (16 * MIB if use and n == 1 else 0), "wrong half-page transfer"
            )
            if use:
                require(pages[:n] == seen[start][0][:n], "different allocations")
            require(
                all(pages[-1] != seen[start + j][0][-1] for j in range(i)), "tail alias"
            )


def run(args, folder, mode, plans):
    shared = mode in ("copy", "share")
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("IK2_", "TINTERO_"))
    }
    env.update(json.loads(args.preset.read_text())["env"])
    require(not any(k.startswith("IK2_BATCH_PREFIX") for k in env),
            "the prefill preset must not configure batch prefixes")
    env.update(
        IK2_BATCH="4",
        IK2_CACHE_SLOTS="4",
        IK2_KV="fp8",
        IK2_WARM="",
        IK2_POP_OUT="",
        IK2_PREFIX_STEP="0",
        IK2_PAGED_KV="0",
        IK2_KV_SLABS="0",
        IK2_GRAPH="1",
        ROCBLAS_USE_HIPBLASLT="0",
        IK2_SLOT_TRACE="1",
        IK2_SLOT_PARK_MIB="0",
    )
    if shared:
        env.update(
            IK2_BATCH_PREFIX=mode,
            IK2_BATCH_PREFIX_FILE=str(folder / "allow.csv"),
            IK2_SLOT_PARK_MIB="768",
            TINTERO_PREFIX_SCOPE="d" * 64,
            IK2_BATCH_PREFIX_DEVICE_MIB="192" if mode == "share" else "384",
        )
    cmd = [
        args.baseline if mode == "baseline" else args.engine,
        "--serve",
        "--model",
        args.model,
        "--max-context",
        "32768",
        "--chunk",
        "1024",
    ]
    path = folder / f"{mode}.log"
    with (
        path.open("w") as log,
        subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        lines = queue.Queue()
        thread = threading.Thread(
            target=receive, args=(proc.stdout, lines), daemon=True
        )
        thread.start()
        try:
            result = requests(proc, lines, plans, shared)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            thread.join(timeout=5)
    if shared:
        trace(path.read_text(), mode)
    else:
        require("ik2 batch prefix: " not in path.read_text(), "unexpected batch prefix activity")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "baseline", "model", "tokenizer"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument(
        "--preset",
        type=Path,
        default=ROOT / "docs/inkling2-mini/ik2-mini-gfx1201-prefill.json",
    )
    args = parser.parse_args()
    prefixes, plans = examples(args.tokenizer)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "allow.csv").write_text("".join(encode(p) + "\n" for p in prefixes))
        baseline = run(args, folder, "baseline", plans)
        for mode in ("off", "copy", "share"):
            actual = run(args, folder, mode, plans)
            if actual != baseline:
                rids = sorted(set(actual) | set(baseline))
                raise AssertionError(
                    f"{mode} differed on "
                    f"{[rid for rid in rids if actual.get(rid) != baseline.get(rid)]}"
                )
            print(
                f"{mode}: {len(actual)} requests match cold, STOP passed"
                + (", page ownership passed" if mode != "off" else ""),
                flush=True,
            )


if __name__ == "__main__":
    main()
