# Inkling-2-Mini RX 7900 XTX (`gfx1100`) runtime abliteration

The packaged `gfx1100` service image (`docker/package-ik2-gfx1100.sh`) bundles the compiled `tintero` HIP engine (with `IK2_ABLATE_KEEP_NORM`, `IK2_ABLATE_VISITS`, and native `attn_output` LoRA support) plus the 9 KB norm-preserving orthogonalized refusal direction (`v21-pc4.f32`).

- **Zero extra model download:** uses the exact same stock `Inkling-2-Mini-IQ4_NL.gguf` (17.6 GB).
- **Single feature flag:** bundled direction is loaded automatically (`IK2_ABLATE_MODE=auto`) with ablation off by default (bit-identical stock Inkling-2-Mini unless a request sends `"ablate": true`); flip `IK2_ABLATE_MODE=on` (aliases: `1`, `true`, `v21-pc4-kn`, `cyber`) to default all requests to the verified `v21-pc4 @ s=1.6, VISITS=22:48, KEEP_NORM=1` configuration (~114.6 tok/s vs. 118.6 tok/s stock, ~3% overhead when active; per-request `"ablate": false` still returns stock). Set `IK2_ABLATE_MODE=off` to skip loading the direction entirely.

## Quick start (RX 7900 XTX, ROCm)

### Abliterated mode (`3 × 131K` FP8 KV, text-only, no `mmproj` required)
```bash
TINTERO_IMAGE='<your-packaged-gfx1100-image>'
docker run -d --name inkling-2-mini \
  --device /dev/dri --device /dev/kfd \
  --memory 10g --memory-swap 10g \
  -v /path/to/inkling-2-mini:/opt/tintero/models:ro \
  -e IK2_CACHE_SLOTS=3 \
  -e IK2_TEXT_ONLY=1 \
  -e IK2_ABLATE_MODE=on \
  -p 127.0.0.1:8085:8080 \
  "$TINTERO_IMAGE"
```

### Stock mode (A/B comparison on the same GGUF)
Omit `IK2_ABLATE_MODE` (requests default to stock and accept `"ablate": true` per request) or set `IK2_ABLATE_MODE=off` (no direction loaded at all).

### Multimodal mode (with `mmproj-F16.gguf` in `/path/to/inkling-2-mini`)
Omit `IK2_TEXT_ONLY=1` (uses `hip-host-vision` automatically; recommended `IK2_CACHE_SLOTS=1` or `2` on 24 GiB VRAM).

## Environment knobs

| Variable | Default | Description |
|---|---|---|
| `IK2_ABLATE_MODE` | `auto` | `auto` (default: loads `v21-pc4.f32` at `s=1.6, 22:48, keep_norm=1` with ablation off by default per request), `on` / `1` / `true` / `cyber` / `v21-pc4-kn` (loads direction and sets request default `ablate: true`), or `off` / `0` / `false` / `none` (disables direction loading). |
| `IK2_ABLATE` | auto | Prefers `/opt/tintero/models/v21-pc4.f32` if present, else built-in `/opt/tintero/ablate/v21-pc4.f32`. |
| `IK2_ABLATE_SCALE` | `1.6` | Steering strength override when `IK2_ABLATE_MODE` is enabled. |
| `IK2_ABLATE_VISITS` | `22:48` | Residual visit range override. |
| `IK2_ABLATE_KEEP_NORM` | `1` | Preserves L2 residual norm after projection. |
| `IK2_CACHE_SLOTS` | `1` | Parallel KV cache slots (`3` gives `3 × 131,072` FP8 KV on 24 GiB). |
| `IK2_TEXT_ONLY` | `0` | Set `1` to force `ik2-mini-gfx1100-text.json` without loading `mmproj-F16.gguf`. |

## Exporting the image for offline transfer (7900 XTX)
```bash
docker save "$TINTERO_IMAGE" | zstd -T0 -3 -o tintero-gfx1100.tar.zst
# On the target machine:
zstd -dc tintero-gfx1100.tar.zst | docker load
```
