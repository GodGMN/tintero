# Mini prefix grants and private tails

The header `src/ik2/ik2_batch_prefix.hpp` defines the host contract. The
default batch path does not load a grant catalog. The optional
[Mini batch worker](BATCH-PREFIX.md) uses this contract when the operator
explicitly selects `copy` or `share`. The tests below run without a GPU.

## Scope and identity

A trusted scheduler owns one directory per authorization domain and immutable
model configuration. It must keep tenants, model revisions, tokenizers, prompt
templates and KV layouts separate. It must authenticate callers before lookup
and discard bindings and matches when rotating a catalog. The directory cannot
authenticate a request or detect a change of weights.

Catalog input comes only from the operator. Each nonempty line lists one
approved sequence of comma-separated decimal token IDs in vocabulary. A grant
must end on a 1,024-token boundary and leave room for private tokens. The
constructor rejects a malformed catalog as a whole, including duplicate grants.

A match compares every token from the start. Only explicitly listed endpoints
grant reuse, even if a longer sequence passes through the same tree node.
Matches belong to one directory. A match for one request must never be used to
bind another request. A cached page alone grants nothing.

## Ownership

- Bind a listed length, or zero to start cold. Choose `Mapping::Private` for
  fresh pages and private restores. Only `Mapping::ShareFullPages` permits
  aliasing or publication.
- The backend supplies fresh private pages of two disjoint 1,024-token chunks
  and restores the correct state for the matched path. A 3,072-token grant
  permits aliasing the first 2,048 tokens. For the next page, the copy callback
  receives only its first chunk. Each slot writes its own remaining tokens.
- Restore and copy must complete before returning success. A null allocation
  or failed transfer abandons the new binding. Publish only after all writes
  to the prefix have finished. Never retain writable handles across publication.
- Bindings keep pages alive after their producer exits. A directory holds weak
  references, so releasing the last binding frees the page. A backend must wait
  for outstanding device work before releasing a binding.

## Optional host checkpoints

The separate header `src/ik2/ik2_batch_checkpoints.hpp` adds a host-only
`Directory<Chunk>::Store`. It owns its own immutable directory and only accepts
operator grants. There is no worker integration, disk persistence or GPU
synchronization. Tests use synthetic chunks and byte buffers.

- Admit one request per slot. A ticket identifies that admission in one store.
  Stale or foreign tickets cannot open a checkpoint or publish data. The
  scheduler must call `finish` on every exit, including cancellation before
  start, and fence all transfers before releasing buffers. Only a single
  scheduler may use a store. Callbacks are synchronous and non-reentrant.
- `wait` reports an earlier potential producer without blocking. For a stalled
  producer, cancel its ticket after fencing, or start a later request with
  `Start::UseAvailable` to skip waiting. Either start mode uses the longest
  live granted checkpoint strictly shorter than the request. An exact match
  must replay at least the last chunk because checkpoints omit logits.
- `advance` records progress, including when publication fails. Supply fresh
  disjoint buffers and fill only the requested chunks and state. A failed
  transfer exposes no partial checkpoint and releases its temporary buffers.
  Retry only at the same boundary, before advancing private state. After a
  failed restore discard private scratch before retrying or cancelling.
- The byte limit covers each distinct payload chunk once, each checkpoint's
  state and staged bytes. Metadata, allocator overhead, device memory and
  request scratch are separate. Pinned readers can prevent insertion. An
  impossible fit leaves other checkpoints intact. Otherwise the least recently
  used unpinned points are removed before allocation, so a failed allocation
  or copy can still cost cache hits. See `stats().evictions`.
- Lifetime counts successful admissions since publication or the last
  successful restore. At the limit the point stops admitting readers. A pinned
  expired point retains its bytes and blocks replacement at that endpoint
  until the last reader finishes. New requests may replay from a shorter
  grant or start cold. Tickets themselves do not expire.

## Host tests

```sh
work=$(mktemp -d)
for name in ik2_batch_prefix ik2_batch_checkpoints; do
    c++ -std=c++20 -O2 tests/${name}_test.cpp -o "$work/$name" &&
        "$work/$name" || exit 1
done
```
