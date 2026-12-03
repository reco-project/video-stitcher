# GUI Consumer API Friction

Active friction points building the Slint GUI consumer against
reco-core and reco-io.

## Active

### A5-residual. No intra-step heartbeat during very slow steps

**Impact**: Low. The GUI receives no intermediate progress while the engine fits the overlap or extracts audio for synchronization.
A consumer can't distinguish "making progress" from "hung."

### N8. Slint wgpu 28 rendering notifier does not expose AdapterInfo

**Impact**: Low. Blocked on Slint upstream exposing the adapter reference.

### N18. Reported native slider pointer loss inside ScrollView

**Impact**: Low, not reproduced by `camera_slider_keeps_pointer_while_dragging_inside_the_scroller` in `src/ui_tests.rs`, which dispatches continuous pointer input with small vertical deviations. Native pointer delivery still needs verification on the affected desktop. There is no confirmed upstream cause; do not duplicate slider controls or move them solely to hide the report.

## Resolved

### N16. Recording lags preview and drops frames during panning (resolved)

`PreviewBridge` wraps `StitchSession` directly. Quick recording attaches `FfmpegFileEncoder` as a threaded `OutputSink` (`SinkOptions::threaded(4)`), presents and converts each frame in a single stitch render pass (`present_preview_frame`), drops the 1-in-5 display throttle, drains cleanly via `finish_sinks()`, and surfaces sink/finalization errors via UI toasts.

### N20. Preview recording has no image-associated presentation timeline (resolved)

Interactive recording generates strictly monotonic wall-clock `pts_us` timestamps at presentation time (`RecordingClock`), passes them into `StitchSession::present_preview_frame` (and a trailing hold frame on stop-after-pause), and preserves them through the session's triple-buffered GPU readback into the file sink.

### N21. Native file preview delivery (resolved)

`Playback` opens `FileSource` with the display `GpuContext`, selecting native delivery for eligible inputs and host YUV420P at open otherwise. `PreviewFrame` retains the prepared image across pause, seek, and redraw. The CUDA playback regression test in `src/playback/native_tests.rs` exercises seeking, redraw, and teardown.
