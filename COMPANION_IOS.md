# iOS companion (draft server) — status & plan

The Mac-side `bayou --draft-url http://<phone>:8717` consumes draft tokens from
a phone over HTTP. This documents what is open-sourceable today and what is left
to ship the **minimal** companion under the "spec-dec core only" scope.

## What is clean and shippable as-is

`Sources/BayouDraftCore/` in the companion repo is the spec-dec engine and has
**zero** dependency on the capture/memory product:

- `HTTPServer.swift` — the draft/ingest HTTP endpoints
- `ModelState.swift` — the on-device MLX draft model
- `Bonjour.swift` — LAN discovery so the Mac can find the phone
- `Sources/BayouDraftCLI/main.swift` — a headless CLI that runs the server

`ServerCoordinator.swift` (the app-side glue that drives the server) is also
largely clean.

## Why the existing iOS app cannot ship as the "minimal companion"

The `iOSApp/` SwiftUI shell **is** the capture product, not a draft-server UI:

- `BayouDraftApp.swift` boots `MicCaptureService`, `Embedder`, and
  `BroadcastIngestListener` on launch.
- `ContentView.swift` is the "Memories" home screen (quick-capture grid, voice/
  photo/note capture, semantic search, `AskService`).
- `iOSApp/Capture/`, `iOSApp/Memory/`, `iOSApp/Ask/`, and the
  `BroadcastExtension/` (system-audio capture) are the privacy-heavy half that
  the "spec-dec core only" scope excludes.

So this is not a delete-and-ship carve — it needs a small purpose-built shell.

## Remaining work (scoped)

1. **New minimal SwiftUI shell** over `BayouDraftCore` + `ServerCoordinator`:
   start/stop the draft server, show the Bonjour name + listening address +
   model status. Drop `Capture/`, `Memory/`, `Ask/`, `Themes/`, and the
   `BroadcastExtension/` target entirely.
2. **Parameterize the bundled model path.** `project.yml` currently hardcodes
   absolute paths:
   ```yaml
   - path: /Users/you/.cache/moss_draft_model   # ❌ machine-specific absolute path
   - path: /Users/you/.cache/bayou_embedder      # ❌ embedder = capture, drop
   ```
   Replace with a documented `DRAFT_MODEL_DIR` env var (xcodegen does not expand
   `~`), and drop the `bayou-embedder` folder reference (semantic search is out
   of scope). Suggested:
   ```yaml
   - path: ${DRAFT_MODEL_DIR}
     name: draft-model
     type: folder
     buildPhase: resources
   ```
3. **Auth on the LAN endpoints.** The draft/ingest HTTP server is unauthenticated
   — fine for a trusted home LAN, but document the threat model and add an
   optional shared-secret header before publishing.
4. **Privacy doc.** Even after stripping capture, state plainly what the draft
   server does and does not access.

These need an Xcode build/run loop to verify, which is why the core is published
but the app shell is left as the next step rather than shipped unverified.
