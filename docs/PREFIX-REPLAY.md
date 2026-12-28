# Reusing edited prompts on Inkling-2-Mini

This experimental setting defaults to off. Use a dedicated worker for requests
in one trust domain. A cache slot is not an authorization boundary. Leave
`TINTERO_PREFIX_PERSIST_DIR` unset. To disable the option, restart with
`IK2_PREFIX_STEP=0` or remove it from the environment.

## Interior checkpoints on Inkling-2-Mini

Set `IK2_PREFIX_STEP=4096` in the engine environment to save positions inside long
text prompts. Use a single GPU, `--serve`, `IK2_BATCH=1`, one to four cache slots
and a looped model. Omit drafter, LoRA, suffix and sparse decode. Set the step
to a positive multiple of `--chunk` smaller than the context per slot.
The engine rejects unsupported combinations. The startup line starting with
`ik2 prefix: step=` shows the effective chunk and interior limit.

For example, with one slot, 1,024-token chunks and a 4,096-token step, a 15,845-token
prompt can keep points at 4,096, 8,192 and 12,288. Editing token 12,288
(zero-based) leaves 12,288 reusable tokens. Editing token 12,287 leaves 8,192.
A repeat can use all 15,845 with saved logits. A new prompt ending exactly at
an interior point must replay from an earlier checkpoint or from scratch to
compute logits. A generated tail cannot be reused as a prefill checkpoint.
An unaligned end can only answer an exact repeat. Enabling checkpoints also
disables appending directly to the live conversation, so an append can replay
more tokens than with the default policy. The existing ablation and
image checks still apply. Image requests do not create interior points.

The engine selects at most `floor(8 / cache_slots) - 1` interior positions
per slot per fill, spaced over eligible multiples including the last one.
It leaves room for the end of the prompt. History changes invalidate later
positions. Global KV rows remain in place. Each checkpoint saves four convolution
histories per visit and copies the sliding windows to host RAM in chronological
order. Rewinding restores those histories and the circular buffer offsets.
Turning on paged global KV changes the layout within a slot. Each active slot
still has its own global rows.

With several cache slots, an exact repeat of the latest prompt reuses its
snapshot in place. The generated tail can be dropped, leaving an empty slot
for an edited prompt. A rewind past a later checkpoint can still fork to
preserve the longer history.

With packed slot parking, the engine discards an evicted history before
switching slots if it has no usable checkpoint for the incoming request.
This avoids reading that history back from its temporary file. The outgoing
slot can still be parked within the configured budget. These temporary files
are separate from persistent prefixes.

Budget host RAM for the copies even without disk or slot parking. For Mini, 40
sliding visits with 1,024 rows, eight KV heads and 128 elements per head cost
160 MiB per full snapshot in F16, 80 MiB with FP8 windows, plus metadata.
The existing pool has at most eight snapshots across the worker. Window
buffers can stay allocated for reuse until the worker exits. They are separate
from the slot parking budget. The convolution copies stay on the GPU.
Frequent checkpoints add synchronization and transfers to cold prefill. For
short prompts, edits near the beginning, or sessions with no edits, leave the
option off. Failed optional window allocations skip a checkpoint. A cancelled
prefill clears the affected slot, including any points saved during that fill.

## Check on a dedicated Mini worker

Set `MODEL` to the local Mini model path and `IDS` to a file containing a
comma-separated passage with at least two distinct token IDs. Run from
the repository root with a local model. The test sets a two-chunk interval,
uses two slots and checks the reported reuse and eight greedy IDs against
uncached requests. It also checks a repeat before a fork, a shortened prompt
and a retry after STOP. Use the same KV setting throughout.

```sh
IK2_BATCH=1 IK2_KV=fp8 python3 tests/ik2_prefix_cache.py --prefix-points \
    --engine build/tintero --model "$MODEL" --tokens "$IDS" --chunk 1024
```
