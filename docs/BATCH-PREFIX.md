# Sharing approved prompt blocks on Inkling-2-Mini

This experiment targets multiple text requests reading the same manual, tool
output or system prompt in a single HIP worker. It is off by default. It uses
the existing FP8 attention kernels on a single gfx1201 GPU. See also
[edited prompts and persistent checkpoints](PREFIX-REPLAY.md) for single-client
reuse. Those modes have different admission rules.

## Choose a trust boundary first

Run a dedicated server for **one** permission set, one tenant and one API key.
Every client of that worker must be allowed to read every listed prefix and
learn that another request may have used it. Hits are visible in timings,
usage counters and optional diagnostics. Keep the native protocol private.
The native engine assumes its caller has authenticated every client. A scope
digest alone cannot authenticate a request.

A session ID, a different suffix or a client-supplied label does not create
a separate permission set. For mutually isolated sessions use separate server
processes, credentials, labels, catalogs and storage roots. All clients on
one worker have the same grants. If the grants cannot be assigned safely,
leave the feature off and keep the ordinary batch cache disabled as well.

1. Choose public cuts in the token stream rendered by the deployed tokenizer,
   template, reasoning settings and tool definitions. Include the start of
   the prompt, special tokens and headers. Stop before any private content.
   Round each cut **down** to a positive multiple of 1,024 tokens and leave
   room for a private tail. Check that the cut still matches with several
   real suffixes, especially at text boundaries where tokenization may change.
2. Write a file owned by the operator. Each nonempty line lists one complete
   approved prefix starting at token zero, as comma-separated decimal token IDs
   without spaces or a trailing comma. List a shorter fallback separately.
   Duplicate entries, invalid IDs and unaligned lengths fail at startup.
   A shared beginning of two private prompts is never enough to grant a hit.
3. Restrict access to the config, catalog and logs. Give the
   [dedicated server](PREFIX-REPLAY.md#one-trust-boundary-per-worker)
   a single `api_key` in its private JSON config and set `TINTERO_WORKER_DOMAIN`
   in `env`. Keep credentials out of the command line and environment. The engine
   loads a fixed catalog once per engine process. All checkpoints die with
   that process. An automatic restart of the child reopens its configured
   file under the same server identity. Use an immutable, versioned path.
4. Drain and restart the entire server on any change in permissions, key,
   model, tokenizer, template, profile or catalog. Rebuild the file after
   rendering changes. Deleting the file leaves a live child's grants in
   effect and prevents its replacement from loading the catalog.

The HTTP launcher requires an absolute path to a nonempty POSIX regular
file, owned by the service user, readable only by that account (mode
`0600` or `0400`), with one link. Use a separate immutable catalog and
private directory for each worker. The operator must control the parent
directories and writers for the entire lifetime of the server. A check at
startup is not a defense against concurrent writes by the operator.

The frontend checks the file and its contents before starting a child,
including a deferred load, and checks again after `READY`. It refuses to
serve requests if the catalog changes or the new process does not confirm
the policy, slot count and memory budgets. This also applies after a crash.
An older engine that ignores the feature cannot silently enable ordinary
host replay. Remove **all** batch prefix settings and set host parking to
zero when disabling it on a scoped worker.

With this policy active the frontend bypasses automatic prompt memoization
and restoration of earlier reasoning. Supply the intended history on each
turn. Explicitly stored Responses still belong to the authenticated worker.
This does not provide isolation between users sharing a credential.

Provision each catalog with `batch_catalog_directory`. Its parent directory
is private (mode `0700`) and bound to the credential and label. Keep the
root, generated paths, config, public ID input and logs private as well.
After a key or label change, grant access afresh. Do not copy a previous
catalog into a new domain without reviewing every entry.

The example creates a new credential in a private file outside the checkout.
Distribute it only to authorized clients over your usual private channel.
Given a JSON array of IDs of a reviewed **public** prefix with
at least 8,192 tokens, run the following from the repository root. Adjust
the executable, model and tokenizer paths in the resulting file if needed.

```sh
set -e
umask 077
python3 - <<'PY'
import json
import secrets
from pathlib import Path
from serve.prefix_scope import batch_catalog_directory

ids = json.loads(Path("public-ids.json").read_text())
if len(ids) < 8192 or any(type(i) is not int or i < 0 for i in ids[:8192]):
    raise ValueError("check the public token stream")
label = "team-docs-v1"
root = Path.home() / ".config" / "tintero" / label
root.mkdir(mode=0o700, parents=True)
key = secrets.token_urlsafe(32)
grants = batch_catalog_directory(root, label, key) / "public-prefixes.csv"
with grants.open("x") as f:
    for cut in (2048, 8192):
        print(*ids[:cut], sep=",", file=f)

cfg = json.loads(Path("docs/inkling2-mini/ik2-mini-gfx1201-prefill.json").read_text())
args = cfg["args"]
args[args.index("--max-context") + 1] = "40960"
args[args.index("--chunk") + 1] = "1024"
cfg.update(api_key=key, reasoning_effort="none", thinking_budget=0, sampling=dict(temperature=0, top_p=1.0))
cfg["env"].update(
    TINTERO_WORKER_DOMAIN=label, IK2_BATCH_PREFIX_FILE=str(grants),
    IK2_BATCH="4", IK2_CACHE_SLOTS="4", IK2_BATCH_PREFIX="share",
    IK2_BATCH_PREFIX_POLICY="lru", IK2_BATCH_PREFIX_TTL="64",
    IK2_SLOT_PARK_MIB="1024", IK2_RELB="1", ROCBLAS_USE_HIPBLASLT="0",
    IK2_PAGED_KV="0", IK2_KV_SLABS="0", IK2_PREFIX_STEP="0",
    IK2_SUFFIX="0", IK2_SPARSE_DECODE="0",
)
with (root / "worker.json").open("x") as f:
    json.dump(cfg, f, indent=2)
PY
python3 -m serve.server --engine tintero --host 127.0.0.1 \
    --config "$HOME/.config/tintero/team-docs-v1/worker.json"
```

The example uses four slots of 10,240 tokens each. Both prompt and maximum
completion count towards the slot limit. On the native pipe, check the
`INFO` fields `batch_prefix=share`, `prefix_policy=lru`
and `prefix_ttl=64`. A successful startup reports `READY 10240 stop multi=4`.
The HTTP frontend consumes those lines internally.
Send two matching prompts with different private tails. Look for an 8,192-token
hit in prompt accounting. Repeat with the first token changed and check for
zero reuse. A prompt ending exactly at a cut can populate that cut for longer
prompts. Resuming requires at least one new prompt token.

The [offline launch profile](DOCTOR.md#check-a-proposed-mini-launch-offline)
estimates alternatives from a baseline launch. It declines to forecast a
manually configured worker with `explicit_settings`. For a forecast leave
`IK2_BATCH_PREFIX*`, `IK2_SLOT_PARK_MIB` and `IK2_PREFIX_STEP` unset, even
when their values would be `off` or `0`. Keep the actual worker's settings
intact. A forecast never authorizes a catalog or enables sharing.

## Storage and admission

| Setting | Meaning |
| --- | --- |
| `IK2_BATCH_PREFIX` omitted or `off` | Original batch path. A positive host parking budget can enable the conventional cache. |
| `copy` | Deduplicate immutable host segments along shared paths. Restore each slot to private GPU pages. |
| `share` | Also map complete immutable pages between active slots. |
| `IK2_SLOT_PARK_MIB` | Required positive budget for checkpoint payloads in pinned host memory. |
| `IK2_BATCH_PREFIX_TTL` | Count admissions since last use, including unrelated requests. Expire before lookup on admission 64 by default. A TTL of 1 prevents hits on any later admission. |
| `IK2_BATCH_PREFIX_POLICY` | Only `lru` is supported. It is the default. |
| `IK2_BATCH_PREFIX_DEVICE_MIB` | Omit for on-demand global KV pages. An explicit VRAM limit requires a fixed pool. Size the pool in whole pages between one slot's capacity and the capacity of all slots combined. Zero is invalid. |
| `IK2_SLOT_TRACE=1` | Print per-slot lifetimes, copies, page identifiers, waits and eviction decisions to stderr. Keep traces private. |

Each checkpoint holds 16 MiB per 1,024 global KV rows and 87,719,936 bytes
for 40 sliding windows and all convolution histories. The latter resume into
private slot state. When this mode is on the preflight charges the entire
pinned payload budget, even if the worker has yet to admit a reader. A fixed
pool replaces the global rows in the device estimate. With on-demand pages
the check still counts full private capacity. Both include page tables.
The host budget excludes bookkeeping, allocator overhead,
token IDs and unrelated allocations. Under pressure an unpublished point
can be skipped. The default expires a checkpoint at the 64th admission
after publication or last restore. A TTL of one expires it at the very
next admission. Already admitted requests can still share newly published
work. Expiration immediately prevents a new lookup. Live readers
retain ownership until their stream work completes.

A global KV page contains 2,048 rows across the eight global visits and costs
32 MiB. A hit ending halfway through a page copies the first half to a private
page before the next write. Complete pages can stay shared while readers
overlap. The last reader releases them. A later request can restore from RAM.
The pool, if configured, must be a multiple of 32 MiB and fit between one
and all private contexts, inclusive. For the example that is 160 to 640 MiB.
A request can wait for an earlier producer or enough free pages for its
maximum length. Without a fixed pool the engine allocates pages on demand.
Leave headroom for weights, local KV, scratch, graphs and other users.

Host admission accounts for shared chunks and pinned readers before
evicting anything. Otherwise an allocation can evict an older unused point
and fail to capture its replacement. This costs future hits. No partial
checkpoint becomes visible. A point retained past expiry by an active
reader remains unavailable until its last reader leaves. A full, private
slot allocation can fail before the scheduler publishes device addresses.
The request then ends with an error and drops its reservation.

The [host contract](IK2-PREFIX-GRANTS.md) describes the ticket and lifetime
rules. Each queued restore waits for its own transfers before releasing
temporary references. This prioritizes correctness and adds synchronization.
This integration has no measured throughput or latency guarantee.

## Compatibility and rollback

Use the looped Mini model, 2–8 slots, one GPU, FP8 linear KV, flash attention,
MMA mode 3, subwave decode and 1,024-token prefill chunks. The worker checks
that the loop gives eight global and forty sliding visits. Use a per-slot
context divisible by 2,048. Keep disk parking, persistent prefixes, paging,
managed KV, suffix prediction, sparse decode, ablation, draft, images and
LoRA disabled. Use greedy decoding for comparisons. Batching and
scheduling can affect floating-point results. Validate ID parity and latency
on your own prompts before use.

The CPU tests cover [grants](../tests/ik2_batch_prefix_test.cpp),
[admission and expiration](../tests/ik2_batch_checkpoints_test.cpp)
and [device bindings with simulated chunks](../tests/ik2_batch_queue_test.cpp).
They exercise allocation failure, partial copies, reuse after cancellation
and release. On a HIP test machine,
`ctest -R '^ik2_batch_slabs$'` in the build directory checks both KV writes
and reads after a captured graph is replayed with different page addresses.

Run the [manual device regression](../tests/ik2_batch_sharing.py) from the
repository root on an isolated gfx1201 worker. Build both binaries with
the same HIP toolchain and flags. Use a baseline from just before batch
page sharing landed (for example `8fb19f3f`, the first parent of #337).

```sh
python3 -B tests/ik2_batch_sharing.py \
    --engine build-ik2/tintero --baseline /path/to/unmodified/tintero \
    --model models/Inkling-2-Mini-IQ4_NL.gguf --tokenizer ik2/tokenizer
```

Override the shipped prefill preset with `--preset` if needed. Leave batch
prefix settings out of the preset. The script creates a temporary allowlist
from a synthetic tokenized fixture. It runs three batches of four requests
and five single requests in each of four fresh processes. It compares the
baseline's completed greedy token streams with the candidate under the
default (off), `copy` and `share` settings. One single request is cancelled
after prefill starts and excluded from the token comparison.

The two reuse modes also exercise image rejection, duplicate request IDs,
in-flight STOP accounting and sequential ID reuse. The trace ties admission,
binding, saves and release to one request ID, slot and serial. It checks
fences, page counts, copy-on-write transfers, full-page aliases and private
tails. A final group of four readers must hold their pages concurrently.
After each has emitted a token, the script sends `QUIT` and drains stdout
through EOF. A completion from any of those readers fails the check.
These four interruptions check lifetime and cleanup only.
Token identity for completed runs does not establish logit identity.

The separate CPU queue test covers cancelling a deferred ticket, eviction
at a tight host limit, expiry while pinned and reclamation on last release.
Run it from the repository root with a C++20 compiler.

```sh
mkdir -p build-check
c++ -std=c++20 -O2 tests/ik2_batch_queue_test.cpp -o build-check/ik2_batch_queue_test
build-check/ik2_batch_queue_test
```

This regression does not measure latency or peak memory and
cannot establish stream ordering on other hardware. Keep traces and the
allowlist private. CI runs only the host checks. To replay the offline
protocol and trace tests locally, run

```sh
python3 -B -m unittest discover -s tests -p 'test_ik2_batch_sharing.py'
```

To roll back, drain the worker and restart with the original profile. Remove
the `IK2_BATCH_PREFIX*` settings and restore the old host parking budget
(zero for a scoped worker). Keep server authentication and tenant isolation.
There is no checkpoint file to migrate. The operator's token list remains
sensitive after shutdown.
