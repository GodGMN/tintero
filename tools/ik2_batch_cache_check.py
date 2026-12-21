"""Compare Inkling batch prefix restore and live LoRA against cold greedy requests."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from ik2_live_lora_check import build_adapters


def check(engine, model, directory, kv, paged, budget):
    env = dict(os.environ, IK2_BATCH="3", IK2_KV=kv, IK2_PAGED_KV=str(paged),
               IK2_LIVE_LORA="1", IK2_SLOT_PARK_MIB=str(budget))
    args = [str(engine), "--model", str(model), "--serve", "--ctx", "3072", "--chunk", "64"]
    with subprocess.Popen(args, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def read():
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine stopped with status {proc.wait()}")
            return line.split()

        def send(command):
            print(command, file=proc.stdin, flush=True)

        def expect(tag):
            row = read()
            assert row[0] == tag, row
            return row

        def generate(prompts):
            result = {}
            tokens = {rid: [] for rid in prompts}
            for rid, (adapter, ids) in prompts.items():
                send(f"GEN 12 rid={rid} temperature=0 lora_generation={adapter} " + ",".join(map(str, ids)))
            while len(result) < len(prompts):
                row = read()
                assert row[0] in ("T", "PP", "DONE"), row
                rid = int(row[1])
                if row[0] == "T":
                    tokens[rid].append(int(row[2]))
                if row[0] == "DONE":
                    assert row[6] in ("stop", "length") and tokens[rid], row
                    result[rid] = (tokens[rid], int(row[-1]))
            return result

        try:
            while read()[0] != "READY":
                pass
            for index, (path, scale) in enumerate(build_adapters(model, directory), 1):
                send(f"LORA_LOAD {index} " + f"{path}:{scale * 12}".encode().hex())
                expect("LORA_OK")
            prompt = [10 + (i * 1777) % 31007 for i in range(128)]
            extended = prompt + [101, 202, 303, 404]
            cold = [generate({1: (i, extended)})[1][0] for i in range(3)]
            assert len({tuple(t) for t in cold}) == 3, "adapters had no effect"
            generate({i+1: (i, prompt) for i in range(3)})
            warm = generate({3-i: (i, extended) for i in range(3)})
            print("Reused tokens by request", {rid: result[1] for rid, result in warm.items()}, flush=True)
            for i in range(3):
                tokens, reused = warm[3-i]
                assert tokens == cold[i], (i, tokens, cold[i])
                assert reused == (len(prompt) if budget == 512 else 0), (i, reused)
            send("GEN 500 rid=5 lora_generation=1 12,13,14")
            expect("PP")
            send("LORA_UNLOAD 1")
            send("STOP 5")
            busy = False
            while True:
                row = read()
                if row[0] == "LORA_ERR":
                    busy = "in use" in " ".join(row)
                if row[0] == "DONE":
                    assert busy and "cancel" in row, row
                    break
            send("LORA_UNLOAD 1")
            expect("LORA_OK")
            send("GEN 1 rid=6 lora_generation=1 12,13,14")
            expect("ERR")
            assert generate({7: (0, extended)})[7][0] == cold[0]
            print(f"PASS {kv=} {paged=} {budget=} base + two adapters, prefix, cancellation, unload", flush=True)
            return cold
        finally:
            if proc.poll() is None:
                send("QUIT")
                proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for kv in ("fp8-global", "fp4-global"):
            reference = check(args.engine, args.model, Path(tmp), kv, 0, 0)
            for budget in (512, 1):
                assert check(args.engine, args.model, Path(tmp), kv, 1, budget) == reference
