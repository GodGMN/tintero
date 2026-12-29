# Observe a Mini launch without changing it

The server defaults to `--experimental-memory off`. This leaves the observer
unloaded. With `--experimental-memory shadow`, the server estimates costs at
startup and restart. There is no apply mode in this change. The server still starts the configured command, passes
the same environment and leaves cache ownership, admission and eviction to
the original engine. A deferred worker waits until its first real launch.

## Scope

The only modeled cases are a single editor and four readers on a dedicated
Linux HIP worker with a Ryzen 9 9900X and a 250 W gfx1201 card. The Mini FP8
prefill preset, explicit controls, command geometry, calibration and permission
checks live in [the launch profile](../serve/memory/profile.py). The estimates
are specific to the measured configurations. A suggested policy does not prove
a latency improvement, a quality guarantee or sufficient memory on another host.

Use a [dedicated server](PREFIX-REPLAY.md#one-trust-boundary-per-worker)
with one API key and a `TINTERO_WORKER_DOMAIN`. The frontend binds the observer
to the derived worker identity before startup. A missing or changed identity
disables the forecast. A catalog, when supplied, must be a private local file
containing only explicitly approved token prefixes. A request cannot grant
permission, change a catalog or supply a launch forecast. A positive sharing
forecast grants no permission and does not activate shared pages.

If observer setup fails, correct the configuration or permissions and
restart the entire HTTP server. Reloading the model alone keeps the same
disabled observer.

After successful setup, the observer checks the worker binding, effective
command and environment, file access and catalog identity at each launch.
A failed check clears the previous forecast and logs a reason. Restoring
the original inputs allows a new forecast at the next launch. Changing the
authorized scope or catalog requires a new declaration and server restart.

The tests use simulated hardware and calibration. The [doctor interface](DOCTOR.md)
supplies the exact visible RAM constraint when available. The optional
[Linux HIP adapter](../serve/memory/hip_facts.py) reuses the same probe and
AMD telemetry for the actual PCI path. Its operator-invoked calibration is
separate from startup. No observation launches a probe or changes a device
setting. Leave the feature off outside this specific test profile.

## Example on the reference host

First [measure the link](DOCTOR.md#optional-mini-link-calibration) with the
same device visibility, exact binary and model you will serve. Use a private
copy of the [prefill preset](inkling2-mini/ik2-mini-gfx1201-prefill.json).
Configure its paths, top-level `api_key` and `env.TINTERO_WORKER_DOMAIN`,
then add the [profile controls](DOCTOR.md#check-a-proposed-mini-launch-offline).
Leave both `TINTERO_PREFIX_SCOPE` and `TINTERO_PREFIX_PERSIST_DIR` unset,
including in the server's environment. The server derives the scope.
Neither forecast profile supports disk prefix persistence. The optional
catalog lists authorized token IDs and is separate from the disk store.
For a single editor the maximum context is 32768 and the chunk size is
4096. Use the following top-level fields, substituting the private absolute
calibration path. Keep the forecast consistent with your workload.

```json
{
  "sampling": {"temperature": 0, "top_p": 1},
  "memory_policy": {
    "calibration": "/private/calibration.json",
    "quality": "original",
    "workload": {
      "sessions": 1, "prompt_tokens": 15845, "output_tokens": 32,
      "shared_tokens": 11888, "reuse_percent": 100, "cache_mib": 1024
    }
  }
}
```

```sh
python3 -m serve.server --engine tintero --host 127.0.0.1 \
    --config /private/mini.json --experimental-memory shadow
```

The default quality policy retains the original plan. Only use `evaluated`
for a workload and profile you have validated. An optional four-reader
catalog must be inside the dedicated operator's `scope-<worker digest>`
directory (owned by the worker account, mode `0700`, stable trusted
ancestors). Leave the catalog out to observe a worker without prefix grants.
Do not place keys, the worker digest or catalog contents in a replay file.

## Offline verification

Run these checks without a GPU.

```sh
python3 -B -m unittest serve.test_memory_profile serve.test_memory_observation
```

A successful observation emits a local `[tintero] memory` line with a JSON
object. A missing input produces a reason and a null trace. The fields
`claimed=false`, `attempts=0` and `applied=null` reflect the absence of an
allocation or a policy change. Keep local logs private. To check a decision,
save only the inner `trace` object from a valid observation as `trace.json`.

```sh
python3 -m serve.memory.replay check trace.json
python3 -m serve.memory.replay check trace.json --limit-mib ram 4096
```

The second command simulates a smaller budget and leaves the original
record unchanged. The reader verifies the saved decision before simulation.
Remove the optional flag and restart to stop observation.
