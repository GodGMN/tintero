"""Exercise the Metal engine's serving protocol with a real Inkling-2-Mini GGUF."""

import argparse
import queue
import subprocess
import threading


PROMPT = "371,151451,149879,151194,149884"  # The capital of France is
EXPECTED = [152717, 13]  # Paris.


def tokens(result):
    return [int(line.split()[1]) for line in result if line.startswith("T ")]


def check(exe, model, check_window=False):
    context, chunk = (2048, 128) if check_window else (1024, 4)
    with subprocess.Popen(
        [exe, "--serve", "--model", model, "--max-context", str(context), "--chunk", str(chunk)],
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
            send("QUIT")
            assert engine.wait(timeout=30) == 0
        finally:
            if engine.poll() is None:
                engine.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build-metal/tintero")
    parser.add_argument("--check-window", action="store_true", help="compare cached and cold decode after window wrap")
    args = parser.parse_args()
    check(args.exe, args.model, args.check_window)
    print("Metal serving smoke check passed")
