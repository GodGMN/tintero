"""Check request IDs and unique values under mixed greedy and unseeded DFlash2 traffic."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
from jinja2 import Environment

from ik2_retrieval import FINAL, ROOT, STOP, Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--draft", required=True)
    args = parser.parse_args()
    cfg = json.loads(args.preset.read_text())
    tok = Tokenizer.from_dir(cfg["tokenizer"])
    stop, = tok.encode(STOP, parse_special=True)
    template = Environment().from_string((ROOT / "tools/ik2/chat_template.jinja").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_")}
    env.update(cfg["env"], IK2_BATCH="8", IK2_DRAFT_PROBE="2", IK2_DFLASH2_SAMPLE="prob",
               TINTERO_SPEC_METRICS="1", IK2_SEED="158")
    cmd = [args.engine, "--serve", *cfg["args"], "--draft", args.draft]
    codes = random.Random(158).sample(range(100000, 1000000), 32)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as p:
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    if "multi=8" not in line.split():
                        raise RuntimeError(line)
                    break
            else:
                raise RuntimeError("engine failed to start")
            for wave in range(4):
                pending = {}
                for index in range(8):
                    rid = 101 + (7 - index if wave % 2 else index)
                    code = str(codes[wave * 8 + index])
                    question = f"The unique archive code is {code}. Reply with only that six-digit code."
                    chat = template.render(messages=[dict(role="user", content=question)], tools=[],
                                           add_generation_prompt=True, reasoning_effort="none")
                    ids = tok.encode(chat + FINAL, parse_special=True)
                    temp = index % 2
                    pending[rid] = (code, temp, [])
                    p.stdin.write(f"GEN 24 rid={rid} temperature={temp} top_p=1 stop_token={stop} "
                                  + ",".join(map(str, ids)) + "\n")
                p.stdin.flush()
                while pending:
                    line = p.stdout.readline()
                    fields = line.split()
                    if not fields or fields[0] not in ("PP", "DONE", "T"):
                        raise RuntimeError(f"unexpected response {line!r}")
                    if fields[0] == "PP":
                        continue
                    rid = int(fields[1])
                    code, temp, answer = pending[rid]
                    if fields[0] == "T":
                        answer.append(int(fields[2]))
                        continue
                    if int(fields[2]) != len(answer) or fields[6] not in ("length", "stop"):
                        raise RuntimeError(line)
                    text = tok.decode(answer).partition("<|end_message|>")[0].strip()
                    print(json.dumps(dict(wave=wave, rid=rid, expected=code, answer=text, correct=text == code,
                                          temperature=temp, finish=fields[6])), flush=True)
                    del pending[rid]
        finally:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.close()
        if p.wait():
            raise RuntimeError(f"engine exited with {p.returncode}")


if __name__ == "__main__":
    main()
