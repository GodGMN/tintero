"""Measure final answers, sampling and long-context retrieval on a native Inkling server."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from jinja2 import Environment

from ik2_r9700 import cases
from ik2_retrieval import FINAL, ROOT, STOP, Tokenizer, requests as retrieval_requests, responses


# These tasks require an answer in the final channel. Never execute generated code.
PROBLEMS = [
    ("A warehouse starts with 83 boxes, ships 27 and receives 4 crates of 9 boxes. How many boxes remain?", 92),
    ("A 320 euro price falls 15 percent and then rises 25 percent. What is the resulting price?", 340),
    ("A bus leaves at 09:47 and arrives at 12:13 the same day. How many minutes did it travel?", 146),
    ("How many positive integers less than 50 are divisible by 3 or 5, counting each once?", 22),
    ("A rectangle has perimeter 54 and length 16. What is its area?", 176),
    ("A bag has 3 red and 5 green marbles. How many unordered pairs contain exactly one red marble?", 15),
    ("What does Python print?\nprint(sum(x*x for x in range(6) if x % 2))", 35),
    ("What does Python print?\na = [3, 5, 7]\nb = a[:]\nb[0] = 9\nprint(sum(a) + b[0])", 24),
    ("What does Python print?\nprint(len(set('abracadabra')) * 3)", 15),
    ("What does Python print?\nx = 2\nfor i in range(4):\n    x = x * 2 - i\nprint(x)", 21),
    ("What does Python print?\nprint(sum(list(range(10))[1:9:3]))", 12),
    ("What does Python print?\nprint(sum(i for i in range(20) if i % 4 == 2))", 50),
]
OPEN = [
    "Explica en español por qué hay estaciones en la Tierra. Usa dos frases y menciona los hemisferios.",
    "Devuelve solo JSON con las claves total y media para los datos 4, 8, 12, 16. Usa números.",
    "Write a Python function unique(xs) that removes duplicate integers in first-seen order. Include one example.",
    "A train covers 90 km in 1.5 hours, stops for 30 minutes and covers 60 km in one hour. "
    "Explain how to compute its average speed including the stop.",
]


def requests(tok, preset, folder, extra_draws=False):
    template = Environment().from_string((ROOT / "tools/ik2/chat_template.jinja").read_text())
    stop, = tok.encode(STOP, parse_special=True)

    def chat(text, effort):
        prompt = template.render(messages=[dict(role="user", content=text)], tools=[],
                                 add_generation_prompt=True, reasoning_effort=effort)
        return ",".join(map(str, tok.encode(prompt, parse_special=True)))

    suites = {name: lines for name, _, lines in cases(preset["tokenizer"], folder, True)}
    questions = [json.loads(line) for line in (ROOT / "tests/fixtures/ik2-quality.jsonl").read_text().splitlines()]
    yield "warmup", 0, None, suites["speed"][0]
    settings = [] if extra_draws else [(0, 1), (1, 17), (1, 43), (1, 79)]
    for temp, seed in settings:
        for i, (q, line) in enumerate(zip(questions, suites["short"], strict=True)):
            yield "choice", i, "ABCD"[q["answer"]], f"GEN 8 {temp} 1 {seed} {stop} {line.split()[-1]}"
        for i, (question, answer) in enumerate(PROBLEMS):
            ids = chat(question + "\nGive a brief explanation and finish with #### followed by the integer.", "none")
            yield "numeric", i, str(answer), f"GEN 512 {temp} 1 {seed} {stop} {ids}"
        for i, question in enumerate(OPEN):
            ids = chat(question, "high")
            yield "open", i, None, f"GEN 1024 {temp} 1 {seed} {stop} {ids}"
    # The first token is sampled from prefill. Look at the second token to exercise verification.
    question = "Randomly choose one of these two answers: Pick red or Pick blue. Output exactly the two words."
    prompt = chat(question, "none") + "," + ",".join(map(str, tok.encode(FINAL, parse_special=True)))
    if extra_draws:
        for i in range(1536):
            yield "draw", i, None, f"GEN 5 1 1 {3000 + i} {stop} {prompt}"
        return
    for i in range(272):
        yield ("draw" if i < 256 else "repeat"), i % 256, None, f"GEN 5 1 1 {1000 + i % 256} {stop} {prompt}"
    corpus = (ROOT / "data/bench-corpus/prompt_8k.txt").read_text()
    for i, (phrase, ids) in enumerate(retrieval_requests(tok, [32704, 65472, 131008], 50, corpus, True)):
        payload = ",".join(map(str, ids))
        yield "retrieval", i, phrase, f"GEN 64 0 1 1 {stop} {payload}"
        yield "replay", i, None, f"GEN 33 0 1 1 - {payload},371"


def score(kind, expected, text, finish):
    if kind == "retrieval":
        answer = text.partition("<|end_message|>")[0].strip()
        return answer, answer.lower().rstrip(".") == expected
    if kind in ("draw", "repeat"):
        answer = text.partition("<|end_message|>")[0].strip()
        return answer, finish == "stop" and answer in ("Pick red", "Pick blue")
    if kind == "choice":
        answer = text.partition("<|end_message|>")[0].strip()
        match = re.fullmatch(r"\(?([A-D])\)?[.]?", answer)
        return answer, bool(match and match[1] == expected)
    answer = text.rsplit(FINAL, 1)[1].partition("<|end_message|>")[0].strip() if FINAL in text else ""
    if kind == "numeric":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", answer)
        return answer, bool(finish == "stop" and numbers and float(numbers[-1]) == int(expected))
    return answer, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--draft")
    parser.add_argument("--extra-draws", action="store_true", help="only run the independent 1536-seed follow-up")
    parser.add_argument("--probe", type=int, choices=[2, 8], default=8)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.preset.read_text())
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_dir(cfg["tokenizer"])
    batch = list(requests(tok, cfg, folder, args.extra_draws))
    opts = cfg["args"]
    if "--draft" in opts:
        parser.error("use the target-only Prefill preset and --draft")
    opts[opts.index("--max-context") + 1] = "131072"
    if args.draft:
        opts.extend(["--draft", args.draft])
    env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_")}
    env.update(cfg["env"], IK2_BATCH="1", IK2_DRAFT_ADAPT="1", IK2_DRAFT_PROBE=str(args.probe),
               IK2_DFLASH2_SAMPLE="prob", TINTERO_SPEC_METRICS="1")
    with (folder / "engine.log").open("w") as log, (folder / "metrics.log").open("w") as err:
        subprocess.run([args.engine, *opts, "--serve-ik2"], env=env, text=True, check=True, stdout=log, stderr=err,
                       input="\n".join([x[-1] for x in batch] + ["QUIT", ""]))
    metrics = [json.loads(l.split(" ", 1)[1]) for l in (folder / "metrics.log").read_text().splitlines()
               if l.startswith("SPEC_METRICS ")]
    runs = list(responses((folder / "engine.log").read_text().splitlines()))
    if args.draft and len(metrics) != len(batch):
        raise ValueError("missing speculative metrics")
    with (folder / "results.jsonl").open("w") as out:
        for j, ((kind, i, expected, command), run) in enumerate(zip(batch, runs, strict=True)):
            ids, seen, cached, finish, pp, tg = run
            _, limit, temp, _, seed, _, prompt = command.split()
            if seen != prompt.count(",") + 1 or not ids or finish not in ("stop", "length"):
                raise ValueError(f"invalid request {j}")
            if finish == "length" and len(ids) != int(limit):
                raise ValueError(f"short generation {j}")
            if (kind == "replay" and cached != seen - 1) or (kind == "retrieval" and cached):
                raise ValueError(f"unexpected cache hit count {j}")
            text = tok.decode(ids)
            answer, correct = score(kind, expected, text, finish)
            if metrics and metrics[j]["emitted"] != len(ids):
                raise ValueError(f"speculative metrics out of order at {j}")
            rounds = metrics[j]["modes"].get("dflash2", {}).get("rounds", 0) if args.draft else 0
            print(json.dumps(dict(kind=kind, index=i, temperature=int(temp), seed=int(seed), expected=expected,
                                  answer=answer, correct=correct, finish=finish, generated=len(ids), seen=seen,
                                  cached=cached, prefill_s=pp, decode_s=tg, rounds=rounds, ids=ids)), file=out)


if __name__ == "__main__":
    main()
