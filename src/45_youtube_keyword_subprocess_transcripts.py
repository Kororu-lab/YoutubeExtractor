from __future__ import annotations

import argparse
import json
import subprocess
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
    clean_text,
    config_policy_columns,
    fetch_text_url,
    first_keyword_cue,
    iter_caption_choices,
    keyword_status,
    normalize_video_frame,
    parse_caption_cues,
    parse_caption_payload,
    read_optional,
    row_keyword_in_metadata,
    summarize_query_feedback,
    write_frame,
)


def load_config(run_root: Path) -> KeywordConfig:
    path = run_root / "keyword_config.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return KeywordConfig(
        keyword=clean_text(data.get("keyword")),
        slug=clean_text(data.get("keyword_slug") or data.get("slug")),
        variants=[clean_text(v) for v in data.get("keyword_variants", []) if clean_text(v)],
        queries=[clean_text(v) for v in data.get("queries", []) if clean_text(v)],
        base_dir=Path(data.get("base_dir") or run_root.parent.parent),
        namespace=clean_text(data.get("namespace")) or run_root.name,
        policy_profile=clean_text(data.get("policy_profile")) or "strict_default",
        official_policy=clean_text(data.get("official_policy")) or "strict_pass_only",
        uncertain_official_policy=clean_text(data.get("uncertain_official_policy")) or "reject",
        natural_speech_policy=clean_text(data.get("natural_speech_policy")) or "strict",
        accept_subtitle_only=bool(data.get("accept_subtitle_only", False)),
    )


def query_has_keyword(value: object, config: KeywordConfig) -> bool:
    status, _normalized = keyword_status(clean_text(value), config)
    return status in {"keyword_exact", "keyword_variant"}


def select_targets(videos: pd.DataFrame, config: KeywordConfig, limit: int) -> pd.DataFrame:
    if videos.empty:
        return videos
    out = videos.copy()
    if "video_id" not in out.columns:
        return out.iloc[0:0]
    done = out.get("transcript_hydration_status", pd.Series("", index=out.index)).fillna("").astype(str).ne("")
    retryable = out.get("transcript_hydration_status", pd.Series("", index=out.index)).fillna("").astype(str).str.startswith(
        ("caption_error:HTTPError:HTTP Error 429", "metadata_timeout", "metadata_error")
    )
    candidate = out.get("candidate_status", pd.Series("", index=out.index)).fillna("").astype(str).eq("candidate")
    official = out.get("official_filter_status", pd.Series("", index=out.index)).fillna("").astype(str).eq("pass")
    title_query_evidence = out.apply(row_keyword_in_metadata, axis=1)
    query_evidence = out.get("search_query", pd.Series("", index=out.index)).map(lambda value: query_has_keyword(value, config))
    prior_family = out.get("query_family", pd.Series("", index=out.index)).fillna("").astype(str).eq("channel_caption_probe")
    target = out[candidate & official & (~done | retryable) & (title_query_evidence | query_evidence | prior_family)].copy()
    if target.empty:
        return target
    rank = pd.to_numeric(target.get("query_rank_score", pd.Series(0, index=target.index)), errors="coerce").fillna(0)
    target["_subprocess_transcript_priority"] = rank
    target.loc[query_evidence.reindex(target.index, fill_value=False), "_subprocess_transcript_priority"] += 1000
    target.loc[title_query_evidence.reindex(target.index, fill_value=False), "_subprocess_transcript_priority"] += 500
    target.loc[prior_family.reindex(target.index, fill_value=False), "_subprocess_transcript_priority"] += 250
    target = target.sort_values(["_subprocess_transcript_priority", "video_id"], ascending=[False, True])
    return target.head(limit)


def fetch_info(url: str, timeout: int) -> tuple[dict[str, object], str]:
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--dump-single-json",
        "--skip-download",
        "--no-warnings",
        "--no-playlist",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {}, "metadata_timeout"
    if proc.returncode != 0:
        err = clean_text(proc.stderr or proc.stdout)
        return {}, f"metadata_error:{err[:180]}"
    try:
        return json.loads(proc.stdout), "ok"
    except Exception as exc:
        return {}, f"metadata_json_error:{type(exc).__name__}"


def hydrate_one(row: pd.Series, config: KeywordConfig, metadata_timeout: int, caption_timeout: int) -> dict[str, object]:
    url = clean_text(row.get("url") or row.get("webpage_url"))
    if not url:
        return {"transcript_hydration_status": "missing_url"}
    info, status = fetch_info(url, metadata_timeout)
    if status != "ok":
        return {"transcript_hydration_status": status}
    last_error = ""
    for source_name, language, entry in iter_caption_choices(info):
        try:
            payload = fetch_text_url(clean_text(entry.get("url")), timeout=caption_timeout)
            transcript = parse_caption_payload(payload, clean_text(entry.get("ext")))
            cues = parse_caption_cues(payload, clean_text(entry.get("ext")))
        except Exception as exc:
            last_error = f"{type(exc).__name__}:{str(exc)[:120]}"
            continue
        if not transcript:
            continue
        transcript_status, normalized = keyword_status(transcript, config)
        cue_patch = first_keyword_cue(cues, config) if transcript_status in {"keyword_exact", "keyword_variant"} else {}
        return {
            "transcript_text": transcript[:20000],
            "transcript_hydration_status": "ok_subprocess",
            "transcript_source": source_name,
            "transcript_language": language,
            "transcript_keyword_status": transcript_status,
            "transcript_keyword_normalized": normalized[:500],
            "metadata_json": json.dumps(info, ensure_ascii=False, default=str),
            **cue_patch,
            **config_policy_columns(config),
        }
    if last_error:
        return {"transcript_hydration_status": f"caption_error:{last_error}", "transcript_keyword_status": "keyword_absent"}
    return {"transcript_hydration_status": "no_korean_caption", "transcript_keyword_status": "keyword_absent"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Robust per-video subprocess transcript hydration for keyword collection.")
    parser.add_argument("--run-root", default="data/youtube/keywords2/crosswalk_road/v1")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--metadata-timeout", type=int, default=25)
    parser.add_argument("--caption-timeout", type=int, default=12)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    config = load_config(run_root)
    videos_path = run_root / "manifests" / "videos.parquet"
    videos = read_optional(videos_path)
    if videos.empty:
        print("no videos")
        return 1
    targets = select_targets(videos, config, args.limit)
    print(f"targets={len(targets)}")
    if targets.empty:
        return 0

    out = videos.copy()
    keyword_hits = 0
    for idx, (_row_index, row) in enumerate(targets.iterrows(), start=1):
        video_id = clean_text(row.get("video_id"))
        patch = hydrate_one(row, config, args.metadata_timeout, args.caption_timeout)
        status = clean_text(patch.get("transcript_hydration_status"))
        keyword_status_value = clean_text(patch.get("transcript_keyword_status"))
        if keyword_status_value in {"keyword_exact", "keyword_variant"}:
            keyword_hits += 1
        print(f"{idx}/{len(targets)} video={video_id} status={status} keyword={keyword_status_value}")
        mask = out["video_id"].fillna("").astype(str).eq(video_id)
        for key, value in patch.items():
            if key not in out.columns:
                out[key] = ""
            out.loc[mask, key] = value

    out = normalize_video_frame(out, config)
    write_frame(out, videos_path)
    summarize_query_feedback(config)
    print(f"keyword_hits={keyword_hits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
