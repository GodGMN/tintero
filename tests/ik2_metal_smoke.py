"""Exercise the Metal engine's serving protocol with a real Inkling-2-Mini GGUF."""

import argparse
import queue
import subprocess
import threading


PROMPT = "371,151451,149879,151194,149884"  # The capital of France is
EXPECTED = [152717, 13]  # Paris.


def tokens(result):
    return [int(line.split()[1]) for line in result if line.startswith("T ")]


def check(exe, model, check_window=False, check_lookup=False, dspark=None, adaptive=False):
    context, chunk = (2048, 128) if check_window else (1024, 4)
    extra = ["--lookup", "2"] if check_lookup else []
    if dspark:
        chunk = 128
        extra = ["--dspark", dspark]
        if adaptive:
            extra.append("--adaptive")
    if check_lookup:
        invalid = subprocess.run([exe, "--serve", "--model", model, "--chunk", "4", "--lookup", "3"],
                                 capture_output=True, text=True, timeout=10)
        assert invalid.returncode != 0 and "leave two slots" in invalid.stderr, invalid
    with subprocess.Popen(
        [exe, "--serve", "--model", model, "--max-context", str(context), "--chunk", str(chunk), *extra],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as engine:
        lines = queue.Queue()

        def read_output():
            for line in engine.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        threading.Thread(target=read_output, daemon=True).start()

        def send(command):
            engine.stdin.write(command + "\n")
            engine.stdin.flush()

        def until(prefix):
            seen = []
            while True:
                line = lines.get(timeout=120)
                if line is None:
                    raise RuntimeError(f"engine exited waiting for {prefix}: {seen}")
                seen.append(line)
                if line.startswith(prefix):
                    return seen

        def check_rollback(prompt, expected):
            # Stop before consuming the current proposal. The stop token is
            # emitted to the client but is not part of the retained history.
            kept = ",".join([prompt, *map(str, expected[:-1])])
            reused = str(len(kept.split(",")))
            for continuation in (kept, f"{kept},{expected[-1]}"):
                send(f"GEN 32 stop_token={expected[-1]} {prompt}")
                stopped = until("DONE ")
                finish, accepted, offered = stopped[-1].split()[5:8]
                assert finish == "stop" and tokens(stopped) == expected, stopped
                assert int(offered) > int(accepted), stopped

                send(f"GEN 6 {continuation}")
                warm = until("DONE ")
                assert warm[-1].split()[-1] == reused, warm
                if continuation == kept:
                    assert tokens(warm)[0] == expected[-1], warm

                # Force a cold prefill and check the target and the drafter.
                send("GEN 1 198")
                until("DONE ")
                send(f"GEN 6 {continuation}")
                cold = until("DONE ")
                assert cold[-1].split()[-1] == "0", cold
                assert tokens(warm) and tokens(warm) == tokens(cold), (warm, cold)
                if dspark:
                    assert warm[-1].split()[6:8] == cold[-1].split()[6:8], (warm, cold)
                    assert int(warm[-1].split()[7]) > 0, warm

            # Cancel during decode and replay a matching prefix. A cancelled
            # draft must not leave even a partially reusable batch behind.
            send(f"GEN 32 {prompt}")
            first = until("T ")
            send("STOP")
            cancelled = until("DONE ")
            assert cancelled[-1].split()[5] == "cancel", cancelled
            emitted = tokens(first + cancelled)
            send(f"GEN 1 {prompt}," + ",".join(map(str, emitted)))
            replay = until("DONE ")
            assert tokens(replay) and replay[-1].split()[-1] == "0", replay

        try:
            ready = until("READY ")
            assert any(line.startswith("INFO ") and "backend=metal" in line.split() for line in ready), ready
            assert ready[-1] == f"READY {context} stop", ready

            send(f"GEN 1 {PROMPT}")
            result = until("DONE ")
            initial = tokens(result)
            assert initial == EXPECTED[:1] and result[-1].split()[5] == "length", result

            send(f"GEN 1 temperature=0.7 top_k=1 seed=42 {PROMPT}")
            result = until("DONE ")
            assert tokens(result) == initial, result

            send(f"GEN 2 {PROMPT}")
            result = until("DONE ")
            assert tokens(result) == EXPECTED, result
            assert result[-1].split()[5:] == ["length", "0", "0", "5"], result

            send(f"GEN 2 stop_token={initial[0]} {PROMPT}")
            result = until("DONE ")
            assert tokens(result) == initial, result
            assert result[-1].split()[5] == "stop", result

            for command in ("GEN 2 -1", f"GEN {context} {PROMPT}"):
                send(command)
                result = until("DONE ")
                assert result[0].startswith("ERR "), result

            send("GEN 2 " + ",".join(["151451"] * 256))
            until("PP ")
            send("WRAP")
            send("STOP")
            result = until("DONE ")
            assert result[-1].split()[5] == "cancel", result

            send(f"GEN 1 {PROMPT}")
            result = until("DONE ")
            assert tokens(result) == initial, result
            if check_window:
                # Extend a cached prefix past the 1,280-cell local cache, then replay cold.
                prefix = ",".join(["151451"] * 1280)
                send(f"GEN 1 {prefix}")
                assert until("DONE ")[-1].split()[5] == "length"
                send(f"GEN 2 {prefix},{PROMPT}")
                extended = until("DONE ")
                assert extended[-1].split()[-1] == "1280", extended
                send(f"GEN 1 {PROMPT}")
                assert tokens(until("DONE ")) == initial
                send(f"GEN 2 {prefix},{PROMPT}")
                cold = until("DONE ")
                assert cold[-1].split()[-1] == "0", cold
                assert tokens(cold) and tokens(cold) == tokens(extended), (cold, extended)
            if check_lookup:
                repeated = f"{PROMPT},152717,13,198,{PROMPT}"
                send(f"GEN 3 {repeated}")
                result = until("DONE ")
                assert tokens(result)[:2] == EXPECTED, result
                assert result[-1].split()[6:8] == ["1", "1"], result

                check_rollback(repeated, EXPECTED)
                send(f"GEN 3 temperature=0.7 top_k=1 seed=42 {repeated}")
                result = until("DONE ")
                assert tokens(result)[:2] == EXPECTED, result
                assert result[-1].split()[6:] == ["0", "0", "0"], result
            if dspark:
                # A fresh Python request. Top-k 1 gives a deterministic undrafted reference.
                code = ("3711,149878,152743,150131,149882,159490,150103,158099,161959,149879,"
                        "161002,11,149899,149878,156469,1485,149880,150921,157257,153671,13,"
                        "159049,150130,152743,150406,13,150166,161043,13,68014,68790,4326,198")
                send(f"GEN 32 temperature=0.7 top_k=1 seed=42 {code}")
                reference = until("DONE ")
                assert reference[-1].split()[6:8] == ["0", "0"], reference
                send(f"GEN 32 {code}")
                result = until("DONE ")
                assert len(tokens(result)) == 32 and tokens(result) == tokens(reference), result
                accepted, offered = map(int, result[-1].split()[6:8])
                assert 0 < accepted <= offered, result
                # The sixth token falls inside a multi-token DSpark proposal.
                check_rollback(code, tokens(reference)[:6])
                send(f"GEN 2 {PROMPT}")
                assert tokens(until("DONE ")) == EXPECTED
            send("QUIT")
            assert engine.wait(timeout=30) == 0
        finally:
            if engine.poll() is None:
                engine.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build-metal/tintero")
    parser.add_argument("--check-window", action="store_true", help="compare cached and cold decode after sliding-window wrap")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dspark", help="check learned drafting against top-k 1 with a DSpark GGUF")
    modes.add_argument("--check-lookup", action="store_true", help="check greedy prompt lookup and early stops")
    parser.add_argument("--adaptive", action="store_true", help="enable the adaptive DSpark policy")
    args = parser.parse_args()
    if args.adaptive and not args.dspark:
        parser.error("--adaptive requires --dspark")
    check(args.exe, args.model, args.check_window, args.check_lookup, args.dspark, args.adaptive)
    print("Metal serving smoke check passed")
