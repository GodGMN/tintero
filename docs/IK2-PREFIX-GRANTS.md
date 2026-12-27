# Mini prefix grants and private tails

The header `src/ik2/ik2_batch_prefix.hpp` defines a host-only contract. Only the
test creates a directory. No worker reads a catalog, shares a cache, or changes
how it handles a request.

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

This single-scheduler contract provides no persistent storage, capacity policy,
GPU synchronization or cross-process sharing. The test models a chunk with an
integer and exercises success, rejection, cleanup and retry.

```sh
work=$(mktemp -d)
c++ -std=c++20 -O2 tests/ik2_batch_prefix_test.cpp -o "$work/ik2_batch_prefix_test"
"$work/ik2_batch_prefix_test"
```
