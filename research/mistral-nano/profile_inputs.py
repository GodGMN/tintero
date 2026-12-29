"""Convert the previous IQ fixtures, verifying identical token IDs."""
import hashlib
import sys
from pathlib import Path


def generate(folder, raw, follow=False):
    specs = (Path(__file__).parent/"gpu/iq/prompts.txt").read_text().splitlines()
    lines = raw.read_text().splitlines()
    if len(specs) != 6 or len(lines) != 6:
        raise ValueError("Expected the six IQ fixtures")
    plans = {"control": ["JCTRUW", "JCTRUWWURTCJ", "JWURTCCTRUWJ", "JBBJ"],
             "trace": ["J", "J", "JCTRUW", "JB"]}
    if follow:
        plans = {"control": ["JCF", "JCFFCJ", "JFCCFJ", "JBBJ"], "trace": ["J", "J", "JCF", "JB"]}
    for label, orders in plans.items():
        with (folder/(label+".in")).open("x") as f:
            for name, spec, line, order in zip(["warm", "code", "records", "long"], specs[2:], lines[2:], orders):
                n, limit, _, *ids = line.split()
                if len(ids) != int(n) or hashlib.sha256(",".join(ids).encode()).hexdigest() != spec.split()[-1]:
                    raise ValueError(f"{name} IDs differ")
                print(name, n, limit, order, *ids, file=f)


if __name__ == "__main__":
    generate(Path(sys.argv[2]), Path(sys.argv[1]), sys.argv[3:] == ["--follow"])
