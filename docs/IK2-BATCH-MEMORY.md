# Planning Mini batch reservations

The C++ preflight estimator accepts three optional **total byte counts** in
`MemoryPlanInputs`. All default to zero. The current worker supplies none of
them. These inputs affect estimates only. They neither allocate pages nor
enable sharing.

| Field | Effect |
| --- | --- |
| `batch_global_bytes` | A fixed pool covering all global K and V visits and slots. A nonzero value replaces the private global KV term at startup and at full context. All local rings stay private. |
| `batch_table_bytes` | Device work storage for all K and V page pointers. With tables alone, the full private KV estimate remains in force. |
| `batch_host_bytes` | A pinned checkpoint payload ceiling charged once to host work. The existing pinned margin rules and explicit overrides apply. |

For a nonzero reservation the caller must supply a single-GPU grouped plan
with one cache slot per sequence. Managed, paged, VMM and slab KV and host
slot exchange are excluded. A fixed pool also requires table bytes.
An incompatible plan raises `std::invalid_argument`. An added reservation
that overflows a valid estimate raises `std::overflow_error`.

For example, consider eight sequences at 32,768 positions, eight global
visits, 40 local visits, 2,048 local rows and 1,024 bytes each for K and V.
Private KV needs 4,096 MiB global and 1,280 MiB local. A hypothetical 768 MiB
global pool would budget 2,048 MiB for KV. With 2,048 rows per page and
64-bit pointers the tables add 16 KiB of device work. A separate 512 MiB host
budget adds 512 MiB to pinned work. These are arithmetic examples.

The caller must validate the pool geometry and enforce its capacity at
runtime. This preflight cannot establish that the requested sequences fit
simultaneously, that host memory is available when telemetry is missing, or
that a driver allocation will succeed.

Run the CPU tests from the repository root.

```sh
work=$(mktemp -d)
c++ -std=c++20 -O2 -pthread -Isrc/ik2 tests/ik2_memory_plan_test.cpp -o "$work/plan"
"$work/plan"
```
