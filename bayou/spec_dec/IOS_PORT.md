# iOS port of the bayou draft server

This is the spec for porting `bayou.spec_dec.server` from Python to a
Swift + MLX-Swift iOS app. The Mac-side bayou code (`client.py` + `loop.py`)
stays identical — only the server reimplemented.

## Goal

iPhone 17 Pro Max (12 GB RAM, A19/A20 GPU, MLX-Swift support) runs a
~2 GB Qwen3-1.7B as the draft model. Mac runs target (Qwen3-30B, V3, etc.)
and connects over USB-C wired networking. Spec-dec draft work moves off
the Mac → Mac MLX has more headroom for the target → effective decode
throughput improves 2-3x.

## Wire protocol (verbatim, Python server is the reference impl)

```
GET  /health
  → 200 {"ok": true, "model": "<dir>", "vocab_size": N, "cache_offset": N}

POST /reset                              → {"ok": true, "cache_offset": 0}
POST /prefill {tokens: [int]}            → {"ok": true, "cache_offset": N}
POST /draft   {prev_token: int|null, n}  → {"tokens": [int], "cache_offset": N}
POST /rewind  {n: int}                   → {"ok": true, "cache_offset": N}
```

Cache offset always reflects the number of tokens currently in the KV
cache. Client (bayou Mac side) uses it to assert state consistency
between requests.

## Apple Silicon / MLX-Swift notes

- Use MLX-Swift's `load(modelPath:)` (mirrors Python's `mlx_lm.load`).
- KV cache types live in `MLXLMCommon` — `KVCache` protocol with
  `update`, `state`, equivalents to Python's. `make_prompt_cache(model)`
  → `model.makePromptCache()` in Swift.
- For `/rewind`, there's `trimPromptCache(_:_:)`.
- HTTP server: easiest is **Vapor** (Swift on iOS) or **swift-nio**'s
  HTTP/1.1 server. Vapor is simpler; ~100 lines for these 5 endpoints.

## Networking from Mac → iPhone over USB-C

The iPhone exposes its HTTP server on `localhost:8717` from the iOS
side. To reach it from Mac:

1. **USB-C peer networking** (preferred): iOS configures the USB
   connection to expose a network interface. macOS sees the iPhone as a
   network peer. Use the iPhone's link-local IP (e.g. `fe80::xxx%en6`).
2. **Wi-Fi direct (AWDL)**: works without cables but higher / variable
   latency. Acceptable for casual use, bad for tight spec-dec loops.
3. **Bonjour/mDNS service**: iPhone advertises `_bayou-draft._tcp` so
   Mac auto-discovers. Easy with `Network.framework`.

## Memory + thermal expectations on iPhone

- Qwen3-1.7B Q4: ~1 GB; iOS allows ~8-10 GB user memory; lots of headroom.
- Sustained Metal load drains battery ~25-30%/hr and gets the phone warm.
  For agent-scale workloads (minutes of continuous decode), this is fine.
- Background app: iOS will suspend an app in background after ~30s
  unless it has a real-time audio session or similar. The draft-server
  app needs a foreground UI to stay alive. Easy: keep it open with a
  status screen showing requests/sec + cache offset.

## Latency budget

Spec-dec step = 1 × /draft + 1 × /rewind = 2 RTTs. Over USB-C peer
networking, RTT is ~2 ms. So spec-dec adds ~4 ms / step of network
overhead. With K=4 and ~70% accept rate (~3 tokens / step), that's
~1.3 ms/token of network cost — negligible vs the ~30 ms / token the
Mac's target forward already takes.

## Build steps (high level)

1. New SwiftPM iOS project; add MLX-Swift, MLXLMCommon, Vapor.
2. App ships a model bundle (Qwen3-1.7B converted via mlx-lm tools
   in the standard format).
3. SwiftUI shell: settings (port, model path), status (token count,
   cache offset), start/stop server.
4. Vapor routes mirroring the 5 endpoints, calling into MLX-Swift.
5. Bonjour advertisement so Mac auto-discovers.
6. Test against `bayou.spec_dec.client.RemoteDraftClient` by pointing
   it at the iPhone's URL. Should "just work" — same protocol.

## Validation checklist

- [ ] `curl http://<iphone>:8717/health` returns the model name
- [ ] `RemoteDraftClient.health().vocab_size == target.vocab_size`
  (both must use the same Qwen3 tokenizer)
- [ ] `bench_remote_spec_dec.py` runs with `--draft-url http://<iphone>:8717`
  and shows accept rate > 50%, speedup > 1.5x
- [ ] iPhone stays under 90 °C surface during a 5-minute decode run
- [ ] iPhone reconnects cleanly after USB disconnect/reconnect
