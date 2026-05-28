# YoutubeExtractor

Local, ASR-verified YouTube keyword utterance collection for Korean speech snippets.

This project discovers public YouTube videos, downloads candidate audio locally with `yt-dlp`, runs local `faster-whisper` ASR, and keeps only short target/context clips where the target keyword or a registered ASR variant is heard in the audio.

## What Counts As Accepted

Accepted clips require local audio evidence:

- `audio_keyword_supported=true`
- `asr_keyword_status in {keyword_exact, keyword_variant}`
- `quality_status=accepted_auto`
- default policy: `official_filter_status=pass`

Titles, descriptions, snippets, and captions are discovery evidence only. They can prioritize downloads or focus ASR around a cue, but they do not make a clip accepted by themselves.

## Setup

```powershell
uv pip install -r requirements.txt
```

If CUDA is available, `faster-whisper` will use it through its normal runtime path. CPU mode also works but is slower.

## Basic Usage

Inspect current manifests:

```powershell
python src\42_youtube_keyword_batch_collect.py --keyword-config configs\keywords.example.json report
```

Generate/search candidates and keep collecting until each selected keyword reaches a target:

```powershell
python src\42_youtube_keyword_batch_collect.py --keyword-config configs\keywords.example.json --keyword water_play collect-until --target-accepted 20 --download-limit 2 --verify-limit 2 --asr-model small --expand-queries
```

Run transcript/caption hydration for already discovered videos:

```powershell
python src\45_youtube_keyword_subprocess_transcripts.py --run-root data\youtube\keywords2\crosswalk_road\v1 --limit 100
```

Recover a focused cue with local ASR when the normal VAD pass misses it:

```powershell
python src\47_youtube_keyword_caption_asr_recover.py --run-root data\youtube\keywords2\crosswalk_road\v1 --video-id VIDEO_ID --asr-model medium --pad 8 --no-vad
```

Build a standalone demo/audit HTML for a collected keyword:

```powershell
python src\48_make_demo_html.py --run-root data\youtube\keywords2\water_play\v1 --accepted-only
```

The demo HTML embeds target audio, context audio, and spectrogram images as base64 by default, so it remains viewable when copied away from the runtime folder. Use `--link-media` if you prefer smaller HTML files with local file links.

## Output Layout

Runtime data is written under:

```text
data/youtube/keywords2/{keyword_slug}/v1/
```

Important outputs:

- `manifests/videos.parquet`
- `manifests/download_attempts.parquet`
- `manifests/audio_verified_keyword_candidates.parquet`
- `manifests/accepted.parquet`
- `capture_audio_verified/review.html`
- `capture_audio_verified/demo.html`

The repository ignores runtime data, audio, and token files by default.

## Current Status

The original Phonology workspace run reached at least 20 accepted clips for 20 Korean keywords. See `docs/COLLECTION_ASSESSMENT.md` for the snapshot and limitations.

## Limits

This is a general keyword collection framework, not a fully autonomous guarantee that any Korean word will yield balanced data. Low-yield words still need keyword-specific variants, stricter query scoring, and occasional transcript-focused recovery.
