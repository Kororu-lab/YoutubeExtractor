from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from youtube_keyword_core import (  # noqa: E402
    CONTEXT_HALF_SEC,
    TARGET_PAD_SEC,
    KeywordConfig,
    add_keyword_columns,
    audio_duration,
    clean_text,
    config_policy_columns,
    finite_float,
    json_loads,
    keyword_status,
    load_model,
    now_iso,
    occurrence_id,
    quality_for_audio,
    read_optional,
    read_table,
    slugify_keyword,
    summarize_query_feedback,
    tool_versions,
    write_audio_window,
    write_frame,
    write_review,
    write_spectrogram,
)


def load_run_config(run_root: Path) -> KeywordConfig:
    data = json.loads((run_root / "keyword_config.json").read_text(encoding="utf-8"))
    base_dir = Path(clean_text(data.get("base_dir")) or run_root.parent.parent)
    slug = clean_text(data.get("keyword_slug")) or run_root.parent.name
    namespace = clean_text(data.get("namespace")) or run_root.name
    variants_raw = data.get("keyword_variants") or []
    if isinstance(variants_raw, str):
        try:
            decoded = json.loads(variants_raw)
            variants = [clean_text(item) for item in decoded]
        except Exception:
            variants = [clean_text(item) for item in variants_raw.split(",")]
    else:
        variants = [clean_text(item) for item in variants_raw]
    queries_raw = data.get("queries") or data.get("keyword_queries") or []
    if isinstance(queries_raw, str):
        try:
            decoded = json.loads(queries_raw)
            queries = [clean_text(item) for item in decoded]
        except Exception:
            queries = [clean_text(item) for item in queries_raw.split(",")]
    else:
        queries = [clean_text(item) for item in queries_raw]
    keyword = clean_text(data.get("keyword"))
    if keyword and keyword not in variants:
        variants.insert(0, keyword)
    return KeywordConfig(
        keyword=keyword,
        variants=[item for item in variants if item],
        queries=[item for item in queries if item],
        slug=slug,
        base_dir=base_dir,
        namespace=namespace,
        policy_profile=clean_text(data.get("policy_profile")) or "strict_default",
        official_policy=clean_text(data.get("official_policy")) or "strict_pass_only",
        uncertain_official_policy=clean_text(data.get("uncertain_official_policy")) or "reject",
        natural_speech_policy=clean_text(data.get("natural_speech_policy")) or "strict",
        accept_subtitle_only=bool(data.get("accept_subtitle_only") in {True, "true", "True", "1", 1}),
    )


def merged_video_attempt_row(config: KeywordConfig, video_id: str) -> dict[str, object]:
    videos = read_table(config.videos_path)
    attempts = read_table(config.attempts_path)
    v = videos[videos["video_id"].fillna("").astype(str).eq(video_id)]
    a = attempts[attempts["video_id"].fillna("").astype(str).eq(video_id)]
    if v.empty:
        raise SystemExit(f"video not found in videos manifest: {video_id}")
    if a.empty:
        raise SystemExit(f"video has no download attempt: {video_id}")
    ok = a[a["download_status"].fillna("").astype(str).eq("ok")].copy()
    if ok.empty:
        raise SystemExit(f"video has no ok download attempt: {video_id}")
    row = v.iloc[0].to_dict()
    attempt = ok.iloc[-1].to_dict()
    for key, value in attempt.items():
        if key in {"transcript_keyword_start", "transcript_keyword_end", "transcript_keyword_status"} and clean_text(row.get(key)):
            continue
        if clean_text(value) or key not in row:
            row[key] = value
    row["video_id"] = video_id
    row["audio_path"] = clean_text(row.get("audio_path")) or clean_text(attempt.get("audio_path"))
    row["url"] = clean_text(row.get("url")) or clean_text(attempt.get("url"))
    return row


def transcribe_hits(model, probe_path: Path, config: KeywordConfig, vad_filter: bool) -> tuple[list[dict[str, object]], str]:
    segments, _info = model.transcribe(
        str(probe_path),
        language="ko",
        vad_filter=vad_filter,
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    hits: list[dict[str, object]] = []
    text_parts: list[str] = []
    source_suffix = "" if vad_filter else "_no_vad"
    for seg in segments:
        seg_text = re.sub(r"\s+", " ", clean_text(seg.text)).strip()
        if seg_text:
            text_parts.append(seg_text)
        word_hits = 0
        for word in getattr(seg, "words", None) or []:
            word_text = clean_text(getattr(word, "word", ""))
            status, normalized = keyword_status(word_text, config)
            if status in {"keyword_exact", "keyword_variant"}:
                hits.append(
                    {
                        "asr_keyword_status": status,
                        "asr_keyword_text": word_text,
                        "asr_keyword_normalized": normalized,
                        "asr_keyword_start": float(getattr(word, "start")),
                        "asr_keyword_end": float(getattr(word, "end")),
                        "asr_keyword_segment_text": seg_text,
                        "transcript_source": f"asr_word{source_suffix}",
                    }
                )
                word_hits += 1
        if word_hits == 0:
            status, normalized = keyword_status(seg_text, config)
            if status in {"keyword_exact", "keyword_variant"}:
                hits.append(
                    {
                        "asr_keyword_status": status,
                        "asr_keyword_text": config.keyword,
                        "asr_keyword_normalized": normalized,
                        "asr_keyword_start": float(seg.start),
                        "asr_keyword_end": float(seg.end),
                        "asr_keyword_segment_text": seg_text,
                        "transcript_source": f"asr_segment{source_suffix}",
                    }
                )
    return hits, " ".join(text_parts)


def append_records(config: KeywordConfig, records: list[dict[str, object]]) -> pd.DataFrame:
    existing = read_optional(config.candidates_path)
    out = pd.concat([existing, pd.DataFrame.from_records(records)], ignore_index=True, sort=False)
    if "occurrence_id" in out.columns:
        out = out.drop_duplicates("occurrence_id", keep="first")
    out = add_keyword_columns(out, config)
    sort_cols = [col for col in ["video_id", "asr_keyword_start", "occurrence_id"] if col in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    accepted = out[out["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy()
    write_frame(out, config.candidates_path)
    write_frame(add_keyword_columns(accepted, config), config.accepted_path)
    summarize_query_feedback(config)
    write_review(out, config.review_path)
    return accepted


def recover(args: argparse.Namespace) -> None:
    run_root = Path(args.run_root)
    config = load_run_config(run_root)
    config.ensure_dirs()
    row = merged_video_attempt_row(config, args.video_id)
    source_path = Path(clean_text(row.get("audio_path")))
    if not source_path.exists():
        raise SystemExit(f"audio_path missing: {source_path}")
    cue_start = finite_float(row.get("transcript_keyword_start"))
    cue_end = finite_float(row.get("transcript_keyword_end"))
    if cue_start is None or cue_end is None or cue_end <= cue_start:
        raise SystemExit("video row has no usable transcript_keyword_start/end")
    duration = audio_duration(source_path)
    probe_start = max(0.0, cue_start - float(args.pad))
    probe_end = min(duration, cue_end + float(args.pad))
    probe_path = config.tmp_dir / "caption_probe_audio_no_vad" / f"{slugify_keyword(args.video_id)}_{int(round(probe_start * 1000)):08d}.wav"
    if not write_audio_window(source_path, probe_path, probe_start, probe_end):
        raise SystemExit(f"failed to write probe audio: {probe_path}")

    model = load_model(args.asr_model)
    hits, asr_full_text = transcribe_hits(model, probe_path, config, vad_filter=not args.no_vad)
    versions = json_loads(tool_versions(args.asr_model))
    versions["caption_recovery"] = "true"
    versions["vad_filter"] = not args.no_vad
    versions_text = json.dumps(versions, ensure_ascii=False)

    existing = read_optional(config.candidates_path)
    seen = set(existing["occurrence_id"].fillna("").astype(str).tolist()) if "occurrence_id" in existing.columns else set()
    records: list[dict[str, object]] = []
    probe_duration = audio_duration(probe_path)
    source_kind = "caption_cue_probe_audio" if not args.no_vad else "caption_cue_probe_audio_no_vad"
    for idx, hit in enumerate(hits):
        start = finite_float(hit.get("asr_keyword_start"))
        end = finite_float(hit.get("asr_keyword_end"))
        if start is None or end is None or end <= start:
            continue
        global_start = probe_start + start
        global_end = probe_start + end
        occ_id = occurrence_id(args.video_id, global_start, clean_text(hit.get("transcript_source")) or source_kind)
        if occ_id in seen:
            continue
        center = (start + end) / 2.0
        target_start = max(0.0, start - TARGET_PAD_SEC)
        target_end = min(probe_duration, end + TARGET_PAD_SEC)
        context_start = max(0.0, center - CONTEXT_HALF_SEC)
        context_end = min(probe_duration, center + CONTEXT_HALF_SEC)
        target_path = config.capture_dir / "target_audio" / f"{occ_id}_target.wav"
        context_path = config.capture_dir / "context_audio" / f"{occ_id}_context.wav"
        png_path = config.capture_dir / "spectrograms" / f"{occ_id}_spectrogram.png"
        target_ok = write_audio_window(probe_path, target_path, target_start, target_end)
        context_ok = write_audio_window(probe_path, context_path, context_start, context_end)
        png_ok = write_spectrogram(
            probe_path,
            png_path,
            context_start,
            context_end,
            [(start, end, "ASR keyword", "#c83e4d"), (target_start, target_end, "target", "#2d6cdf")],
        )
        quality_status, quality_flags, metrics = quality_for_audio(
            target_path if target_ok else None,
            row.get("title", ""),
            hit.get("asr_keyword_segment_text", ""),
            config.natural_speech_policy,
        )
        if clean_text(row.get("official_filter_status")) not in {"", "pass"}:
            quality_status = "rejected_quality"
            quality_flags = ";".join(part for part in [quality_flags, "official_filter_not_pass"] if part)
        asr_status = clean_text(hit.get("asr_keyword_status"))
        audio_supported = asr_status in {"keyword_exact", "keyword_variant"}
        if not audio_supported:
            quality_status = "rejected_quality"
            quality_flags = ";".join(part for part in [quality_flags, "audio_keyword_not_supported"] if part)
        quality_flags = ";".join(part for part in [quality_flags, "caption_cue_local_asr_recovery"] if part)
        record = dict(row)
        record.update(
            {
                **config_policy_columns(config),
                "occurrence_id": occ_id,
                "video_id": args.video_id,
                "transcript_source": hit.get("transcript_source", ""),
                "asr_full_text": asr_full_text,
                "asr_keyword_text": hit.get("asr_keyword_text", ""),
                "asr_keyword_status": asr_status,
                "asr_keyword_start": round(global_start, 6),
                "asr_keyword_end": round(global_end, 6),
                "asr_keyword_start_in_source": round(start, 6),
                "asr_keyword_end_in_source": round(end, 6),
                "asr_keyword_segment_text": hit.get("asr_keyword_segment_text", ""),
                "audio_keyword_supported": "true" if audio_supported else "false",
                "asr_keyword_capture_status": "created" if target_ok and context_ok and png_ok else "write_failed",
                "target_clip_path": str(target_path.resolve()) if target_ok else "",
                "context_clip_path": str(context_path.resolve()) if context_ok else "",
                "spectrogram_path": str(png_path.resolve()) if png_ok else "",
                "target_clip_start_in_source": round(target_start, 6),
                "target_clip_end_in_source": round(target_end, 6),
                "context_clip_start_in_source": round(context_start, 6),
                "context_clip_end_in_source": round(context_end, 6),
                "source_audio_kind": source_kind,
                "source_audio_path": str(probe_path.resolve()),
                "source_audio_global_offset": round(probe_start, 6),
                "quality_status": quality_status,
                "quality_flags": quality_flags,
                "duplicate_group_id": f"{args.video_id}:{int(round(global_start))}",
                "manual_audit_status": "",
                "collection_run_id": args.run_id,
                "processed_at": now_iso(),
                "tool_versions": versions_text,
                "occurrence_index_in_video": idx,
                "asr_model": args.asr_model,
                "source_full_audio_deleted": "false",
            }
        )
        record.update(metrics)
        records.append(record)

    if not records:
        print("no recovered keyword hits")
        print(asr_full_text)
        return
    accepted = append_records(config, records)
    print(f"recovered records: {len(records)}")
    for record in records:
        print(
            f"{record['quality_status']} {record['asr_keyword_text']} "
            f"{record['asr_keyword_start']}-{record['asr_keyword_end']} "
            f"{record['occurrence_id']}"
        )
    print(f"accepted rows: {len(accepted)}")
    print(f"review -> {config.review_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover keyword clips by focusing local ASR on a subtitle/caption cue.")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--asr-model", default="medium")
    parser.add_argument("--pad", type=float, default=8.0)
    parser.add_argument("--no-vad", action="store_true", help="Disable faster-whisper VAD for the focused cue probe.")
    parser.add_argument("--run-id", default="caption_asr_recover")
    args = parser.parse_args()
    recover(args)


if __name__ == "__main__":
    main()
