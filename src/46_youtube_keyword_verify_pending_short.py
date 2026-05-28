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
    add_keyword_columns,
    clean_text,
    collect_from_audio_row,
    existing_verified_attempts,
    load_model,
    now_iso,
    read_optional,
    read_table,
    row_by_video,
    slugify_keyword,
    summarize_query_feedback,
    tool_versions,
    video_url,
    write_frame,
    write_review,
)


def load_config(run_root: Path) -> KeywordConfig:
    data = json.loads((run_root / "keyword_config.json").read_text(encoding="utf-8"))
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify only short pending downloaded audio rows for a keyword run.")
    parser.add_argument("--run-root", default="data/youtube/keywords2/crosswalk_road/v1")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-duration", type=float, default=240.0)
    parser.add_argument("--title-regex", default="")
    parser.add_argument("--search-regex", default="")
    parser.add_argument("--asr-model", default="medium")
    parser.add_argument("--run-id", default="verify_pending_short")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    config = load_config(run_root)
    attempts = read_table(config.attempts_path)
    videos = read_table(config.videos_path)
    existing = read_optional(config.candidates_path)
    verified = existing_verified_attempts(existing)
    ok = attempts[attempts["download_status"].fillna("").astype(str).eq("ok")].copy()
    ok = ok[ok["audio_path"].fillna("").astype(str).map(lambda p: bool(p) and Path(p).exists())].copy()
    if verified:
        ok = ok[~ok["download_attempt_id"].fillna("").astype(str).isin(verified)].copy()
    durations = pd.to_numeric(ok.get("audio_duration_sec", pd.Series(0, index=ok.index)), errors="coerce").fillna(999999.0)
    ok = ok[durations.le(float(args.max_duration))].copy()
    if args.title_regex:
        ok = ok[ok.get("title", pd.Series("", index=ok.index)).fillna("").astype(str).str.contains(args.title_regex, case=False, regex=True, na=False)].copy()
    if args.search_regex:
        ok = ok[ok.get("search_query", pd.Series("", index=ok.index)).fillna("").astype(str).str.contains(args.search_regex, case=False, regex=True, na=False)].copy()
    ok["_duration"] = pd.to_numeric(ok.get("audio_duration_sec", pd.Series(0, index=ok.index)), errors="coerce").fillna(999999.0)
    ok = ok.sort_values(["_duration", "last_attempt_at"]).head(args.limit).copy()
    print(f"short pending={len(ok)} max_duration={args.max_duration}")
    if ok.empty:
        return 0

    model = load_model(args.asr_model)
    versions = tool_versions(args.asr_model)
    video_rows = row_by_video(videos)
    records: list[dict[str, object]] = []
    seen_occ = set(existing["occurrence_id"].fillna("").astype(str).tolist()) if "occurrence_id" in existing.columns else set()
    for idx, attempt in enumerate(ok.itertuples(index=False), 1):
        video_id = clean_text(getattr(attempt, "video_id", ""))
        attempt_id = clean_text(getattr(attempt, "download_attempt_id", ""))
        row_data = dict(video_rows.get(video_id, {}))
        row_data.update({col: getattr(attempt, col, "") for col in attempts.columns if hasattr(attempt, col)})
        row_data["video_id"] = video_id
        row_data["url"] = clean_text(row_data.get("url")) or clean_text(getattr(attempt, "url", "")) or video_url(video_id)
        row_data["audio_path"] = clean_text(getattr(attempt, "audio_path", ""))
        found = collect_from_audio_row(pd.Series(row_data), model, config, versions, args.run_id)
        if not found:
            found = [
                {
                    **row_data,
                    "occurrence_id": f"yt_{slugify_keyword(video_id)}_nohit_{slugify_keyword(attempt_id)}",
                    "quality_status": "rejected_quality",
                    "quality_flags": "no_audio_keyword_detected",
                    "audio_keyword_supported": "false",
                    "asr_keyword_status": "keyword_absent",
                    "download_attempt_id": attempt_id,
                    "download_status": "ok",
                    "collection_run_id": args.run_id,
                    "processed_at": now_iso(),
                }
            ]
        new_for_attempt = 0
        for record in found:
            record["download_attempt_id"] = attempt_id
            record["download_status"] = "ok"
            record["source_full_audio_deleted"] = "false"
            record["collection_run_id"] = args.run_id
            record["processed_at"] = now_iso()
            occ_id = clean_text(record.get("occurrence_id"))
            if occ_id and occ_id not in seen_occ:
                seen_occ.add(occ_id)
                records.append(record)
                new_for_attempt += 1
        print(f"{idx}/{len(ok)} video={video_id} duration={getattr(attempt, 'audio_duration_sec', '')} found={len(found)} new={new_for_attempt}")
        out = pd.concat([existing, pd.DataFrame.from_records(records)], ignore_index=True, sort=False).drop_duplicates("occurrence_id", keep="first")
        out = add_keyword_columns(out, config)
        write_frame(out, config.candidates_path)
        accepted = out[out["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy()
        write_frame(accepted, config.accepted_path)
        summarize_query_feedback(config)
        write_review(out, config.review_path)
        print(f"accepted={len(accepted)}")
        if len(accepted) >= 20:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
