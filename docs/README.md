# Reco Documentation

This directory is the single source of truth for Reco's technical and user documentation, readable directly on GitHub and published automatically on [reco.cam/docs](https://reco.cam/docs).

## Structure

- [`manifest.json`](./manifest.json) — Canonical page list, sidebar order, titles, icons, descriptions, and generated catalogs. Adding or reordering a page here updates routes, sidebar navigation, Overview cards, titles, and sitemap on the website automatically.
- **Durable Markdown pages (`docs/*.md`):**
  - [`getting-started.md`](./getting-started.md) — Desktop download, source prerequisites, build, and first CLI stitch
  - [`gui-guide.md`](./gui-guide.md) — Desktop GUI workflows, lens profiles, field ROI editor, export, and RTMP
  - [`cli-reference.md`](./cli-reference.md) — Verified CLI examples, preview controls, and live `clap` flag tables (`<!-- generated:cli:* -->`)
  - [`architecture.md`](./architecture.md) — Pipeline overview, workspace crates, system boundaries, and CI verification
  - [`encoding.md`](./encoding.md) — Color passthrough, 10-bit HDR, live encoder/container catalogs (`<!-- generated:encoders -->`, `<!-- generated:containers -->`), audio, and RTMP
  - [`tracking.md`](./tracking.md) — Tracking modes, field ROI, and detection backends
  - [`performance.md`](./performance.md) — GPU backends, NV12/P010 triple buffering, zero-copy decode matrix, lookahead budgets, and profiling
  - [`supported-cameras.md`](./supported-cameras.md) — Rig requirements, projections, KB4 lens profiles, and audio/IMU sync
  - [`api-reference.md`](./api-reference.md) — Rust crate entry points, traits, and Cargo features
- **Code-generated catalogs (`docs/generated/*.json`):**
  - [`generated/encoders.json`](./generated/encoders.json) — Emitted from `ALL_ENCODERS` and `ContainerPolicy` in `reco-io`
  - [`generated/decode_paths.json`](./generated/decode_paths.json) — Emitted from `ALL_DECODE_PATHS` in `reco-io`
  - [`generated/detectors.json`](./generated/detectors.json) — Emitted from `ALL_DETECTOR_BACKENDS` in `reco-detect`
  - [`generated/cli.json`](./generated/cli.json) — Emitted from `Cli::command()` (`clap`) in `reco-cli`
- **Assets (`docs/assets/`):** Optional SVG/PNG illustrations referenced via standard relative Markdown image links (for example, `![Caption](./assets/<diagram>.svg)`) so they render on both GitHub and the website.

## Authoring Principles

1. **Write at the user & system-contract altitude.** Explain what Reco does, how subsystems fit together, and what boundaries users hit — avoid internal struct/function names, line numbers, or bug lists.
2. **Never hand-maintain generated catalogs.** Update Rust source and regenerate JSON via `RECO_UPDATE_DOCS=1`.
3. **Keep discussions on GitHub.** Open design questions and feature tradeoffs live in GitHub Issues and PRs, not in reference docs.
4. **Stay readable on GitHub.** Use standard Markdown (headings, lists, code blocks, pipe tables, blockquotes, relative links). Website-only embeds use HTML comments (`<!-- generated:... -->`, `<!-- visual:... -->`) that stay invisible on GitHub.

## Regenerating Catalogs

`cargo test` checks that `docs/generated/*.json` matches the Rust source and fails if anything drifts (enforced on every PR by the `test` job in `.github/workflows/rust.yml`, which tests `reco-io`, `reco-detect`, and `reco-cli`). To update snapshots after changing encoders, containers, decode paths, detector backends, or CLI flags:

```bash
RECO_UPDATE_DOCS=1 cargo test -p reco-io --lib exported_encoder_catalog_matches_docs_json
RECO_UPDATE_DOCS=1 cargo test -p reco-io --lib exported_decode_paths_catalog_matches_docs_json
RECO_UPDATE_DOCS=1 cargo test -p reco-detect --lib exported_detector_catalog_matches_docs_json
RECO_UPDATE_DOCS=1 cargo test -p reco-cli --bin reco exported_cli_reference_matches_docs_json
```

## Periodic Review

Catalog drift is caught on every PR by the `test` job in `.github/workflows/rust.yml`. Prose pages (`docs/*.md`) are reviewed periodically against merged commits and CI / hardware test results (tracked in [#559](https://github.com/reco-project/video-stitcher/issues/559)).
