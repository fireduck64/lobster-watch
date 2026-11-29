# Lobster Watch

Convert TV episodes and movies into "graphic novel" packages consumable both by multimodal LLM agents (such as `thunk`) and by humans via a static HTML storyboard viewer.

## How It Works

Lobster Watch runs a 5-stage, idempotent pipeline with atomic file writes (`*.tmp` -> `os.replace`) and a `PROCESSING_VERSION` stamp so packages can be safely resumed or upgraded when the pipeline improves.

### 1. Ingest & Subtitles
- Probes video/audio/subtitle streams, chapter markers, and sample aspect ratio (`SAR`) with `ffprobe`, and parses series/season/episode metadata from the file path and container tags.
- Prefers embedded English text subtitles (`subrip`/`mov_text`/`ass`) over bitmap tracks (`dvd_subtitle`), falling back to local `faster-whisper` transcription on GPU only if no text track exists.
- Strips styling markup while preserving `[sound cues]` as stage directions, splitting dual-speaker `- Line 1 / - Line 2` cues, and harvesting closed-caption speaker prefixes (`PICARD:`, `[Man on P.A.]`) as hints.

### 2. Voice Clustering & Cue-Boundary Refinement
- Runs `pyannote/speaker-diarization-community-1` locally on a 16 kHz mono WAV extract to segment speech into anonymous voice clusters (`SPEAKER_00`, `SPEAKER_01`, ...) and compute a 256-d voiceprint centroid for each cluster.
- Aligns spoken subtitle cues to diarization turns. Because diarization HMM smoothing can occasionally swallow brief 1–3 second replies inside another character's monologue, a second pass chains mid-clause sentence continuations and scores each spoken utterance directly against the episode's voiceprint centroids with the speaker embedding model, reassigning short turns when another character in the scene is a much stronger acoustic match.

### 3. Cross-Episode Voice Bank & On-Demand Gemini Speaker ID
- Each episode cluster's voiceprint is first compared via cosine similarity against a persistent, series-scoped SQLite `voicebank.db`. Returning cast members match locally with **zero cloud API calls**. The voice bank also supports multiple voice centroids per character name (handling recast characters, radio/helmet audio, or Trill hosts).
- Only unmatched clusters with enough dialogue trigger a **single** multimodal Gemini call (`gemini-flash-latest` by default):
  - To avoid the "reaction shot" trap (where the camera is pointed at the listener while someone else speaks), Lobster Watch picks up to **4 clean utterances from different scenes** (preferring frames with a single detected face) and stitches them into one 2x2 candidate contact sheet.
  - Gemini receives that 2x2 image, surrounding dialogue excerpts, show/episode metadata, any already-identified cast, and closed-caption hints, and returns structured JSON (`character_name`, `is_named_character`, `confidence`, `reasoning`).
  - High-confidence named characters are automatically enrolled into `voicebank.db` for all future episodes of that series, while generic roles (`P.A. Announcer`, `Computer`, `Guard`) stay out of the voice bank.

### 4. Key-Frame Selection for Storyboards
- Detects actual camera cuts using `PySceneDetect` (`AdaptiveDetector`) and splits unusually long single takes so visual pacing never stalls.
- For each shot, samples interior frames, scales non-square pixels (e.g. `720x480` 4:3 DVD rips) to their true display aspect ratio, and selects the sharpest non-black frame using Laplacian variance.
- Deduplicates repetitive shot-reverse-shot conversation angles within the same scene via perceptual hashing (`dhash` Hamming distance), while using a stricter dedup threshold during silent stretches so visual-only plot beats (establishing shots, sight gags, action sequences) are preserved.
- Caps dense montages gently to hit a comic-book rhythm (~4 panels per ~42 seconds) while breaking pages cleanly on chapter boundaries when present.

### 5. Graphic Novel Packaging
- Composites up to 4 key frames per page into `1024px`-wide 2x2 JPEGs with burned-in `[1] 01:19` panel/timestamp badges, paired with chronological per-page markdown scripts (`page_NNN.md`) and a self-contained dark-mode `index.html` viewer.
- Because panel JPEGs only stamp panel numbers/timestamps (not speaker names), editing any name in `speakers.json` and running `./lobster-watch rerender` updates all markdown, HTML, and `manifest.json` in `<0.1s` without re-decoding video.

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
