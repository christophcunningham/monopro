# Local patch

This directory is upstream [`winit` 0.30.13][crate] (Apache-2.0, see `LICENSE`), vendored for
one fix, marked `LOCAL PATCH` in the source and wired in with `[patch.crates-io]` in the
workspace `Cargo.toml`.

[crate]: https://crates.io/crates/winit/0.30.13

## Window events wait for the handler, even when a file is dragged

### Why

monopro opens a file window inside the event handler that asked for it. Window events that arrive
meanwhile cannot be handled there, so winit queues them for the run loop's default mode, on the
grounds that a modal never enters it. A drag does: AppKit's `NSCoreDragTrackingProc` runs the
default mode, the queued events run inside the handler, and winit panics with "tried to handle
event while another event is currently being handled" in a function that cannot unwind, which
stops the app. Any file dragged over monopro or over its file window could do it. Upstream's newest code still does this (checked 2026-12-26).

### Delta

All in `src/platform_impl/macos/`:

- `app_state.rs`: `ApplicationDelegate::queue_closure` replaces the direct calls to
  `RunLoop::queue_closure`. A closure that comes up while an event is being handled goes to
  `AppState::held`, and `run_held` runs those in order once the handler is done: when the next
  closure comes up, or before the run loop sleeps (`cleared`).
- `window_delegate.rs`: the two scale factor changes go the same way.

### Check

`cargo test -p raw-app --test drag_over_file_window -- --ignored`

Drop this directory when upstream holds queued events while its handler is in use and the check
passes without it.
