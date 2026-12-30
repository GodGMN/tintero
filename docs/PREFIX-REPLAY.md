# Reusing edited prompts and isolating prefix caches

Interior checkpoints and worker scoping are independent and off by default. Use a dedicated worker for requests
in one trust domain. A cache slot is not an authorization boundary. For RAM
only, leave `TINTERO_PREFIX_PERSIST_DIR` unset. To disable checkpoints, restart with
`IK2_PREFIX_STEP=0` or remove it from the environment.

For simultaneous text requests on a dedicated Linux HIP worker, see
`docs/BATCH-PREFIX.md` in the source checkout for your release. The
Windows CUDA package does not support this experiment.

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

## Restarting after an edit

For a dedicated Linux worker with 1,024-token chunks, use the following
settings in addition to the model's normal flags. See the [common persistence
rules](SETTINGS.md#persistent-text-prefixes). Use a new directory per trusted
user and configuration. Files contain **unencrypted token IDs and model state**.

```sh
export IK2_BATCH=1 IK2_PREFIX_STEP=4096 IK2_KV_SLABS=0 IK2_ABLATE_MODE=off
export TINTERO_PREFIX_PERSIST_DIR="$(mktemp -d)"
export TINTERO_PREFIX_PERSIST_MIB=4096
# Required on gfx1201 for this feature, on both runs
export ROCBLAS_USE_HIPBLASLT=0
```

With both options enabled, the worker stores interior checkpoints in the
segmented archive. Only marks from a completed prefill are submitted. A
cancelled prefill discards its new marks. Each write includes a full set of
convolution histories and sliding windows from that mark. Holding the last
saved state also lets the worker append just the additional global rows.
Saving can delay the first token. Loading needs host RAM for the entire hit.
Temporary files and replacements can require extra space.

The step must cover a full sliding window and, for paged KV, a whole number
of 16-token pages. Use contiguous or VMM-backed KV without a loaded ablation
direction. Images and ablated requests bypass the archive. A larger
`TINTERO_PREFIX_PERSIST_STEP` can skip writes but never creates extra marks.
If the directory is unsafe or busy, or the disk profile is unsupported,
check stderr for the reason. RAM checkpoints remain available.

The archive uses the executable and model file identities, context, KV
format, prefill chunk, device profile and arithmetic settings. It also
checks the resolved coda and dense weight formats. With
`IK2_TRANSCODE_CODA=auto`, a change in free VRAM can switch the coda
between Q8 and a 4-bit format. Such a restart needs a fresh prefill.

With the default BLAS profile on gfx1201, logits have differed between processes
even with matching greedy IDs. There, disk replay requires
`ROCBLAS_USE_HIPBLASLT=0`. This can change performance. See [RDNA4](RDNA4.md).
Use fresh storage after changing drivers, libraries or tuning files.

Restart with the same files, settings and directory. Check for
`prefix archive: loaded_tokens=` and compare against a cold worker. Only
a matching checkpoint beyond the in-memory hit and strictly inside the
new prompt qualifies. The final logits stay in the live worker. To roll
back, stop the worker and unset both the step and the persistence directory.
Keep old files separate until they can be removed safely.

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

## One trust boundary per worker

For the native engine behind `serve/server.py`, enable the experimental
`TINTERO_WORKER_DOMAIN` option only on a server dedicated to one operator-approved
identity. Choose a stable, nonsecret label. Provision a different, strong random
API key for every domain. In a private copy of the server config, set the
top-level `api_key` to one printable ASCII string. Use a single-item list if the
key contains a comma. Keep this file readable only by the server account.
Never check it into version control. Add the label to the config's `env` or
set it in the server process, for example on a trusted host.

```sh
TINTERO_WORKER_DOMAIN=assistant-a python3 serve/server.py --engine tintero \
    --config /private/worker-a.json --host 127.0.0.1
```

Do not combine a dedicated worker with `--api-key`, API key environment
settings or `TINTERO_PREFIX_SCOPE`. The server derives the native compatibility
label at startup. A legacy `TINTERO_PREFIX_SCOPE` alone keeps its old meaning.
An empty domain, an ambiguous credential or conflicting labels stop startup.
Use uppercase names. Configure credentials separately from child settings.
In containers, provision private config and data mounts per worker.
Use administrator-controlled paths with trusted ancestors. Keep the roots
stable. Symlinks at a root or worker directory are rejected.

All sessions, slots, parked state and in-memory caches of one worker belong
to that worker. Run distinct workers with distinct credentials for users or
sessions that must be isolated. Clients cannot select another worker's label
through a header or message. The native protocol alone does not authenticate
clients. Never expose it as a shared service. Give separate trust domains
separate cache and log directories, including vision and other optional
stores. A cache identity alone cannot isolate storage quotas or eviction.
A server using several keys cannot enable this option. Treat cache reuse on
such a server as shared.

An authenticated worker is one permission set. Use ordinary replay only for
a dedicated editor whose operator authorizes its complete history. It cannot
enforce public cuts across sessions. A scoped batch worker refuses unrestricted
host replay. The legacy slot disk store is unavailable in scoped mode.

For scoped disk and vision caching, provision separate absolute POSIX roots
with mode `0700`. Each worker uses private subdirectories for its checkpoints
and projections, including their locks and eviction budgets. An invalid
directory stops startup. Never fall back to another tenant's cache.

Use exactly one credential per HTTP request, either a Bearer token or
a single `x-api-key` header. A scoped listener rejects missing, repeated
or conflicting credentials. To revoke access, stop admission and drain
requests before restarting the **entire** server with a new credential,
label and private storage. A child reload cannot change the identity.
Explicitly stored Responses and server state belong to this identity.
Two sessions with the same credential are not isolated tenants.

The server derives a directory name from the label and credential. A changed
credential or label starts a new namespace. The native store also binds the
profile to a compatibility label derived by the launcher from the tokenizer,
template, backend and worker identity. Keep the same credentials,
label, binary, files and settings to resume. Each namespace has a separate
budget. Rotating a key leaves old data on disk. Retire obsolete directories
under your normal retention policy after stopping their workers. Prefix files
can contain prompt data in clear text. Isolation assumes a trusted host and
does not protect against local administrators, forensic recovery or timing
side channels.

On gfx1201, a scoped looped Inkling worker skips disk snapshots unless
`ROCBLAS_USE_HIPBLASLT=0` is set on both runs. RAM reuse is unaffected.
This protects against observed differences in prefill arithmetic across
processes. Test other devices and profiles separately.

## Rollback

Stop the affected worker. Remove `IK2_PREFIX_STEP` or set it to zero to use
the original snapshot path. Unset the persistence directory and budget to
disable disk replay. Keep the API key. Removing `TINTERO_WORKER_DOMAIN`
returns the worker to shared cache semantics, so give it a fresh private
directory before serving any other principal. Rebuild cold from authorized
messages. Never copy a checkpoint between profiles to force a hit.
