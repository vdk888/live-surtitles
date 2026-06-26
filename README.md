# Live Surtitles

A self-hosted, real-time surtitle system for live theater. It listens to a microphone,
matches what actors say against a pre-loaded script, and displays translated subtitles
to an audience on any screen showing a browser page — with zero latency compared to
commercial surtitle boards.

## What it does

You load a bilingual script (source language + translation), run a Python server on a
laptop near the stage, and point a screen at `display.html`. As the actors speak, the
system automatically advances the subtitle display in sync. The operator can override
manually from `operator.html` at any time. A separate `admin.html` cockpit lets a
technical director watch the matcher state in real time.

## Architecture

```
mic.html  ──┐
            ├─► server.py  (WebSocket hub + Whisper ASR + audio-matcher)
operator.html ─► server.py  ──► display.html  (audience screen)
                    │
                 script.json  (the bilingual script)
                 config.json  (tuning parameters)
```

- **server.py** — Async Python server (aiohttp + WebSockets). Streams audio from
  `mic.html`, transcribes chunks with Faster-Whisper, matches against the script using
  a cosine-similarity matcher (with Tier-1/2/3 fallbacks and BGE reranking), and
  pushes the current subtitle to all connected `display.html` clients.
- **display.html** — Fullscreen audience surtitle page. Loads in any browser. Shows one
  or two subtitle lines, animated typewriter effect, configurable font/layout.
- **operator.html** — Operator control panel. Shows the current position, next/prev
  segment, manual GOTO, scene list, and live confidence scores.
- **admin.html** — Technical cockpit: timeline, search-window overlay, audio sparklines,
  cascade depth, settings change history. For the technician, not the stage manager.
- **mic.html** — Microphone capture page (runs in a browser near the mic). Streams
  audio to the server over WebSocket.
- **cockpit-mini.html** — Compact single-page operator view for small screens.

## Quick Start

### Prerequisites

- Python 3.10+
- A microphone
- A screen for the audience surtitle display

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install aiohttp faster-whisper sentence-transformers anthropic numpy scipy
```

### 2. Prepare your script (see detailed section below)

```bash
python prepare_script.py --input my_script.txt --output script.json --title "My Play"
```

### 3. Run the server

```bash
python server.py
```

The server listens on port 8765 by default (configured in `config.json`).

### 4. Open the pages

| Page | URL | Who uses it |
|------|-----|-------------|
| Audience display | `http://localhost:8765/display.html` | Audience-facing screen |
| Operator | `http://localhost:8765/operator.html` | Stage manager / prompt |
| Microphone | `http://localhost:8765/mic.html` | Machine next to the mic |
| Admin cockpit | `http://localhost:8765/admin.html` | Technical director |

Open the display page on the audience screen. Open the mic page on the laptop connected
to the stage microphone. When audio starts flowing and the script is loaded, the system
advances automatically.

## Uploading a Text as Script

### Input format

A plain UTF-8 text file with one paragraph per subtitle block. Blank lines separate
segments. Stage directions in parentheses (e.g. `(Il sort)`) and music cue markers
like `[1. Scene title]` are automatically stripped.

Example `script_fr.txt`:

```
Bienvenue dans ce théâtre.

Ce soir, nous vous présentons une histoire d'amour et de trahison.

— Qui êtes-vous, monsieur ?

— Je suis celui que vous attendiez depuis si longtemps.
```

### Running `prepare_script.py`

**Without translation (source language only):**

```bash
python prepare_script.py \
    --input script_fr.txt \
    --output script.json \
    --title "My Play — Evening Performance" \
    --no-translate
```

This produces `script.json` with each segment having an empty `en` field you can fill
in by hand or later.

**With translation via Claude API:**

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python prepare_script.py \
    --input script_fr.txt \
    --output script.json \
    --title "My Play — Evening Performance"
```

The script calls the Claude API in batches of 20 segments. It costs roughly $0.01–0.05
per production script (depending on length). The translation prompt is generic — edit
`translate_with_claude()` in `prepare_script.py` to add character names, style notes,
or specific vocabulary for your production.

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | required | Path to the source text file |
| `--output` | `script.json` | Path for the output JSON |
| `--title` | `"My Production"` | Production title written into the JSON |
| `--no-translate` | off | Skip translation, output source text only |
| `--max-chars` | 200 | Max characters per subtitle segment |

### Output format

`script.json` is a JSON object:

```json
{
  "title": "My Play",
  "segments": [
    { "id": 1, "fr": "Source language text.", "en": "Translated text." },
    { "id": 2, "fr": "Next subtitle block.", "en": "Translation here." }
  ]
}
```

The `fr` field holds the source (it defaults to "fr" for French productions; the server
uses both fields). The `en` field is what gets displayed. You can use either direction
or extend the schema for additional languages.

### Editing the script

Open `script-edit.html` in a browser (`http://localhost:8765/script-edit.html`) to edit
segment text, merge/split segments, and re-order them — changes save live to `script.json`.

## Embeddings and Model Download

The matcher uses a [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
sentence embedding model and, optionally, a [BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3)
for Tier-1 reranking.

`.npz` embedding files are NOT included in this repo (they're script-specific and large).
Regenerate them after loading your script:

```bash
# Download the models first (one-time)
python tools/download_bge_model.py

# Build per-script embeddings
python tools/build_bge_segment_tokens.py --script script.json
```

The server will also build embeddings on first launch if the `.npz` files are missing.

## Configuration

Edit `config.json` to tune the matcher. Key parameters:

| Key | Default | Description |
|-----|---------|-------------|
| `language` | `"fr"` | Whisper transcription language code |
| `match_threshold` | `0.55` | Minimum cosine similarity to accept a match |
| `match_window_forward` | `15` | How many segments ahead to search |
| `match_window_backward` | `3` | How many segments back to search |
| `chunk_duration_s` | `4` | Audio chunk size fed to Whisper |
| `fade_delay_s` | `4.0` | Seconds after last match before fading display |
| `tier2_enabled` | `true` | Enable wider search when Tier 1 misses repeatedly |
| `t1_rerank_enabled` | `true` | Enable BGE reranking of top candidates |
| `scenes` | `[...]` | Named scene breakpoints (used in operator panel) |

## Windows Launcher (ARM64 Snapdragon)

The `windows/` directory contains `.bat` launchers for ARM64 Windows (tested on
Snapdragon X). Use `install_v5.7_arm64.bat` for initial setup, then `start_v5.7_arm64.bat`
to launch. These scripts install a Python ARM64 environment locally under
`windows/python-arm64/` without touching the system Python.

## License

MIT License

Copyright (c) 2025–2026 Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
