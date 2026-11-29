# Lobster Watch

Convert TV episodes and movies into "graphic novel" packages consumable both by multimodal LLM agents (such as `thunk`) and by humans via a static HTML storyboard viewer.

## Outputs per Media File

Packages are written atomically under `/vault/video/lobster-watch/packages/<relative_media_path>/`:

- `pages/page_001.jpg`, `pages/page_002.jpg`, ... — `1024px`-wide 2x2 key-frame grids with corner panel/timestamp badges (`[1] 01:19`, etc.), SAR-corrected for 4:3 DVD rips and 16:9 HD streams.
- `pages/page_001.md`, `pages/page_002.md`, ... — Synchronized per-page dialogue script with speaker names, `[sound cues]`, and `[Panel N]` markers.
- `speakers.json` — Episode voice-cluster to character mapping (`voicebank`, `gemini`, `cc_hint`, or `unmatched`). Editable for instant `<0.1s` re-renders.
- `index.html` — Self-contained dark-mode graphic novel / storyboard viewer.
- `manifest.json` — Written atomically last; its presence signals a 100% completed package.

Cross-episode character voiceprints are persisted in `/vault/video/lobster-watch/voicebank.db` (supporting multiple voice centroids per character name).

## Setup

```bash
./scripts/setup.sh
cp config.example.toml config.toml
```

Edit `config.toml` and fill in:
1. `gemini_api_key` — Google Gemini API key.
2. `hf_token` — HuggingFace read token after accepting terms at:
   - https://huggingface.co/pyannote/speaker-diarization-community-1

## Usage

```bash
# Process one or more episodes (skips current-version packages; auto-upgrades outdated ones)
./lobster-watch process "/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv"
./lobster-watch process "/vault/video/shows/Babylon 5/Season 01/"*.mp4

# Check status (returns ready / outdated / processing / unprocessed)
./lobster-watch status --json "/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv"

# Edit a speaker name in speakers.json and instantly re-render HTML/markdown/manifest
./lobster-watch rerender "/vault/video/shows/MASH/Season 01/dvd-MASH_S01E01.mkv"

# Inspect stored series voiceprints
./lobster-watch voicebank list
```

## Tests

```bash
./venv/bin/pytest
```
