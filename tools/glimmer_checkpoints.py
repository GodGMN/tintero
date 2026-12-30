"""Time to first token when Glimmer returns to, edits, branches or reloads a long prompt.

Works with builds before the checkpoint tree too, for matched comparisons.
"""
import argparse
import json
import os
import random
import tempfile
from pathlib import Path

from glimmer_agents import FairLock, generate, resident


def text(seed, count):
    rng = random.Random(seed)
    return [rng.randrange(1000, 90000) for _ in range(count)]


def drop_page_cache(directory):
    """Make the next read come from the device. Clean pages only, so sync first."""
    for path in Path(directory).iterdir():
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, default=15)
    parser.add_argument("--length", type=int, default=16384, help="tokens in each long prompt")
    parser.add_argument("--system", type=int, default=6144, help="tokens every agent has in common")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--ram", type=int, default=4096, help="MiB")
    parser.add_argument("--disk", type=int, default=8192, help="MiB")
    parser.add_argument("--directory", help="parent of the temporary disk tier, on the drive to measure")
    args = parser.parse_args()
    if not 2048 <= args.system < args.length - 4096:
        parser.error("use --system of at least 2048, and --length at least 4096 above it")
    system = text(0, args.system)
    first = system + text(1, args.length - args.system)
    second = system + text(2, args.length - args.system)
    third = system + text(3, 2048)
    middle = args.length * 3 // 4
    edited = first[:middle] + text(4, args.length - middle)
    command = [args.model, str(args.length + 4096)]
    if args.draft:
        command += [args.draft, str(args.width)]

    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        env = dict(os.environ, TINTERO_GLIMMER_PARALLEL="1", TINTERO_GLIMMER_REUSE="1", TINTERO_GLIMMER_NO_REUSE="0",
                   TINTERO_GLIMMER_ARCHIVE_MIB=str(args.ram), TINTERO_PREFIX_PERSIST_DIR=directory,
                   TINTERO_PREFIX_PERSIST_MIB=str(args.disk), TINTERO_PREFIX_PERSIST_STEP="4096")
        env.setdefault("TINTERO_GLIMMER_CHECKPOINT_STEP", "4096")
        env.pop("TINTERO_GLIMMER_MAX_PREFILL", None)
        fifo = FairLock()

        def run(steps):
            with resident(args.exe, command, env) as engine:
                generate(engine, fifo, [5] * 128, 4)
                for name, prompt in steps:
                    tokens, stats = generate(engine, fifo, prompt, args.tokens)
                    outputs.setdefault(tuple(prompt), []).append(tokens)
                    print(json.dumps({"case": name, "prompt": len(prompt), "reused": stats["reused"],
                                      "tier": stats.get("cache_tier"), "first_ms": round(stats["first_ms"], 2)}),
                          flush=True)

        outputs = {}
        run([("cold", first), ("second agent, same system prompt", second), ("back to the first", first),
             ("third agent, same system prompt", third), ("edit at 3/4", edited)])
        size = sum(path.stat().st_size for path in Path(directory).iterdir())
        drop_page_cache(directory)
        run([("restart, from disk", first), ("restart, second agent", second)])
        print(json.dumps({"disk_mib": size >> 20,
                          "repeats_match": all(len({tuple(t) for t in o}) == 1 for o in outputs.values())}))


if __name__ == "__main__":
    main()
