from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from youtube_keyword_core import (
    KeywordConfig,
    apply_query_metadata,
    clean_text,
    normalize_query_rows,
    normalize_video_frame,
    now_iso,
    now_stamp,
    read_optional,
    require_yt_dlp,
    video_record,
    video_url,
    write_frame,
)


def load_config(base_dir: Path, slug: str, namespace: str) -> KeywordConfig:
    path = base_dir / slug / namespace / "keyword_config.json"
    if not path.exists():
        raise SystemExit(f"missing keyword config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return KeywordConfig(
        keyword=clean_text(data.get("keyword")),
        variants=[clean_text(value) for value in data.get("keyword_variants", []) if clean_text(value)],
        queries=[clean_text(value) for value in data.get("queries", []) if clean_text(value)],
        slug=clean_text(data.get("keyword_slug") or slug),
        base_dir=base_dir,
        namespace=clean_text(data.get("namespace") or namespace),
        policy_profile=clean_text(data.get("policy_profile")) or "strict_default",
        official_policy=clean_text(data.get("official_policy")) or "strict_pass_only",
        uncertain_official_policy=clean_text(data.get("uncertain_official_policy")) or "reject",
        natural_speech_policy=clean_text(data.get("natural_speech_policy")) or "strict",
        accept_subtitle_only=bool(data.get("accept_subtitle_only", False)),
    )


def channel_entries(channel_url: str, limit: int) -> list[dict[str, object]]:
    yt_dlp = require_yt_dlp()
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "noplaylist": False,
        "extract_flat": "in_playlist",
    }
    if limit:
        opts["playlistend"] = int(limit)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(channel_url, download=False) or {}
    return [entry for entry in info.get("entries") or [] if entry]


def discover_channel(config: KeywordConfig, channel_url: str, query_label: str, limit: int, append: bool = True) -> pd.DataFrame:
    config.ensure_dirs()
    existing = read_optional(config.videos_path) if append else pd.DataFrame()
    rows = existing.to_dict("records") if not existing.empty else []
    seen = set(existing["video_id"].fillna("").astype(str).tolist()) if "video_id" in existing.columns else set()
    query_row = normalize_query_rows(
        [
            {
                "query": query_label or channel_url,
                "query_family": "channel_caption_probe",
                "query_generator": "channel_seed_from_accepted",
                "query_rank_score": 126.0,
                "budget_weight": 1.0,
                "requires_keyword_in_title": "false",
                "semantic_context": "channel_upload_transcript_find",
            }
        ],
        config,
    )[0]
    batch = f"channel_{now_stamp()}"
    discovered_at = now_iso()
    added = 0
    for rank, entry in enumerate(channel_entries(channel_url, limit), 1):
        video_id = clean_text(entry.get("id") or entry.get("video_id"))
        if not video_id or video_id in seen:
            continue
        info = dict(entry)
        info["id"] = video_id
        info["webpage_url"] = clean_text(info.get("webpage_url") or info.get("url") or video_url(video_id))
        info["url"] = info["webpage_url"]
        row = video_record(info, query_label or channel_url, rank, batch, discovered_at, config)
        row = apply_query_metadata(row, query_row, config)
        row.update(
            {
                "discovery_source": "yt_dlp_channel_uploads",
                "metadata_quality": "yt_dlp_channel_flat",
                "scrapling_status": "",
                "scrapling_error": "",
            }
        )
        rows.append(row)
        seen.add(video_id)
        added += 1
    out = normalize_video_frame(pd.DataFrame.from_records(rows), config)
    write_frame(out, config.videos_path)
    print(f"channel={channel_url}")
    print(f"added={added:,} total={len(out):,} -> {config.videos_path}")
    if len(out):
        print(out.groupby(["candidate_status", "official_filter_status", "discovery_source"], dropna=False).size().to_string())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Append videos from a known useful channel for transcript-based keyword probing.")
    parser.add_argument("--base-dir", default="data/youtube/keywords2")
    parser.add_argument("--namespace", default="v1")
    parser.add_argument("--keyword-slug", required=True)
    parser.add_argument("--channel-url", required=True)
    parser.add_argument("--query-label", default="")
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.base_dir), args.keyword_slug, args.namespace)
    discover_channel(config, args.channel_url, args.query_label, args.limit, append=not args.replace)


if __name__ == "__main__":
    main()
