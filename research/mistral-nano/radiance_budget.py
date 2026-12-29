"""Recalculate the Radiance comparison offline. No network or GPU."""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import median

TOOLS = Path(__file__).resolve().parents[2] / "tools/nemochonk"
MIB = 1 << 20
# check_k16.cpp, DMix-Q2_K; actual mem_info_vram_total from the validation window.
FIXED = 3593948416
EXPERTS = 26222788608
DEVICE = 34208743424


def workspace(n, context, steps=0):
    """Mirror Workspace::layout in engine_hip.cu. Each allocation rounds up separately."""
    width, hidden, selected = 3072, 4096, 10
    arrays = [12*n*width, n*width//32*34 + (steps+1)*4]
    arrays += [4*n*d for d in (width, width, 4096, 9216, 4608, 16896, 4096, 1536, 24, 72, 12288, width)]
    arrays += [4*max(context, n*hidden*selected), 4*n*768*selected, 4*n*selected,
               4*(steps+1)*262144, 4*n*selected, 4*n*2048, 8*n*selected*2,
               n*hidden*selected, 2*n*hidden*selected//32]
    return sum((x+255)//256*256 for x in arrays)


def memory():
    state = 32*(24*64*128+16896*3)*4
    print("MiB | batch workspace routes/expert margin_65536 margin_256000 (after 384 MiB reserve)")
    for n in (512, 1024, 2048, 4096):
        margins = []
        for context in (65536, 256000):
            required = FIXED+EXPERTS+2*state+context*8*640*2+workspace(n, context)
            margins.append((DEVICE-required)/MIB - 384)
        print(n, f"{workspace(n,65536)/MIB:.2f}", n*10//512, *(f"{v:.2f}" for v in margins))


def budget(profile):
    sys.path.insert(0, str(TOOLS))
    import summarize_hip as hip
    controls = list(hip.requests(profile))
    if len(controls) != 2 or controls[0][:3] != ("context", "prefill", [512]*128):
        raise ValueError("Expected the archived cold 64 Ki trace")
    times = Counter()
    path, = profile.rglob("*kernel_trace.csv")
    batches = hip.chunks(path, Counter())
    for i in range(128):
        batch = next(batches)
        if batch[0][2:] != ("embed", 512) or sum(e[2].startswith("expert ") for e in batch) != 56:
            raise ValueError("Inconsistent trace")
        for start, end, name, _ in batch:
            times[name] += end-start
        if i+1 in (93, 125, 128):
            n = 512*(i+1)
            total = times.total()/1e9
            q6 = times["dense Q6_K"]/1e9
            pack = sum(t for k, t in times.items() if k.startswith("pack_q6"))/1e9
            moe = sum(t for k, t in times.items() if k.startswith("expert "))/1e9
            gdp = times["recurrent"]/1e9
            attn = sum(t for k,t in times.items() if k.startswith(("index","attention")))/1e9
            other = total-q6-pack-moe-gdp-attn
            goal = n/3222
            print(f"\n{n} tokens | kernel seconds {total:.4f} | at 3222 {goal:.4f} | cut {100*(1-goal/total):.2f}%")
            print("Q6 pack expert GDP attention+index other", *(f"{x:.4f}" for x in (q6,pack,moe,gdp,attn,other)))
            print(f"zero Q6+pack cost ceiling: {n/(total-q6-pack):.1f} tok/s")
            print(f"required Q6+pack+expert factor: {(q6+pack+moe)/(goal-gdp-attn-other):.3f}x")
            # Pure sensitivity, including the optimistic removal of Q6 packing.
            for dense, expert, recurrence, attention in [(4,2,1,1),(4,2,2,2),(6,3,2,2)]:
                s = q6/dense + moe/expert + gdp/recurrence + attn/attention + other
                print(f"zero pack | factors {dense} {expert} {recurrence} {attention} | {n/s:.1f} tok/s")


def counts(gguf, better):
    # Use the caller's reviewed BetterBench checkout, without making HTTP requests.
    sys.path.insert(0, str(TOOLS))
    from bench import Tokenizer, chat
    sys.path.insert(0, str(better))
    from betterbench.prefill import make_prefill_messages
    tok = Tokenizer.from_gguf(gguf)
    rng = random.Random(42)
    sizes = []
    for _ in range(10):
        nonce = f"{rng.randrange(16**8):08x}"
        text = make_prefill_messages(64000, nonce)[0]["content"]
        sizes.append(len(tok.encode(chat(text), parse_special=True)))
    print("Synthetic 64k target, 2 warm-ups + 8 measured", sizes, median(sizes[2:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--betterbench", type=Path)
    args = parser.parse_args()
    if bool(args.gguf) != bool(args.betterbench):
        parser.error("--gguf and --betterbench must be supplied together")
    memory()
    if args.profile:
        budget(args.profile)
    if args.gguf:
        counts(args.gguf, args.betterbench)
