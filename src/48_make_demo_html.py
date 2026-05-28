from __future__ import annotations

import argparse
import base64
import html
import mimetypes
from pathlib import Path

import pandas as pd


def clean(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def read_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def default_manifest(run_root: Path, source: str) -> Path:
    name = "accepted.parquet" if source == "accepted" else "audio_verified_keyword_candidates.parquet"
    return run_root / "manifests" / name


def default_output(run_root: Path | None, manifest: Path | None) -> Path:
    if run_root is not None:
        return run_root / "capture_audio_verified" / "demo.html"
    if manifest is not None:
        return manifest.parent / "demo.html"
    return Path("demo.html")


def existing_path(value: object) -> Path | None:
    text = clean(value)
    if not text:
        return None
    path = Path(text)
    if path.exists():
        return path
    return None


def media_uri(path: Path, fallback_mime: str) -> str:
    mime = mimetypes.guess_type(path.name)[0] or fallback_mime
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def rel_src(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def audio_tag(value: object, base: Path, embed: bool) -> str:
    path = existing_path(value)
    if path is None:
        text = clean(value)
        return f"<span class='missing'>missing{': ' + html.escape(text) if text else ''}</span>"
    src = media_uri(path, "audio/wav") if embed else rel_src(path, base)
    return f"<audio controls preload='none' src='{html.escape(src)}'></audio>"


def image_tag(value: object, base: Path, embed: bool) -> str:
    path = existing_path(value)
    if path is None:
        text = clean(value)
        return f"<span class='missing'>missing{': ' + html.escape(text) if text else ''}</span>"
    src = media_uri(path, "image/png") if embed else rel_src(path, base)
    return f"<img class='spec' src='{html.escape(src)}' alt='spectrogram'>"


def value(row: pd.Series, name: str) -> str:
    return clean(row[name]) if name in row.index else ""


def time_range(row: pd.Series, start_col: str, end_col: str) -> str:
    start = value(row, start_col)
    end = value(row, end_col)
    if not start and not end:
        return ""
    return f"{start}-{end}s"


def summary_block(df: pd.DataFrame) -> str:
    parts = [f"rows: {len(df):,}"]
    if "video_id" in df.columns:
        parts.append(f"videos: {df['video_id'].fillna('').astype(str).replace('', pd.NA).nunique():,}")
    if "keyword_slug" in df.columns:
        parts.append(f"keywords: {df['keyword_slug'].fillna('').astype(str).replace('', pd.NA).nunique():,}")
    lines = [" / ".join(parts)]
    for cols in [
        ["keyword_slug", "quality_status"],
        ["keyword_slug", "asr_keyword_status"],
        ["quality_status", "audio_keyword_supported"],
    ]:
        present = [col for col in cols if col in df.columns]
        if len(present) == len(cols):
            lines.append("")
            lines.append(df.groupby(present, dropna=False).size().to_string())
    return "<pre>" + html.escape("\n".join(lines)) + "</pre>"


def row_html(row: pd.Series, idx: int, base: Path, embed: bool) -> str:
    url = value(row, "url") or value(row, "webpage_url")
    url_html = f"<a href='{html.escape(url)}'>{html.escape(url)}</a>" if url else ""
    keyword = value(row, "keyword") or value(row, "keyword_slug")
    occurrence = value(row, "occurrence_id")
    status = value(row, "quality_status")
    cls = "accepted" if status == "accepted_auto" else ("audit" if status == "needs_audit" else "rejected")
    target_time = time_range(row, "target_clip_start_in_source", "target_clip_end_in_source")
    context_time = time_range(row, "context_clip_start_in_source", "context_clip_end_in_source")
    asr_time = time_range(row, "asr_keyword_start", "asr_keyword_end")
    return (
        f"<tr class='{cls}'>"
        f"<td class='meta'><b>#{idx}</b><br><b>{html.escape(occurrence)}</b><br>"
        f"keyword: <b>{html.escape(keyword)}</b><br>"
        f"title: {html.escape(value(row, 'title'))}<br>"
        f"uploader: {html.escape(value(row, 'uploader'))}<br>"
        f"video_id: {html.escape(value(row, 'video_id'))}<br>"
        f"{url_html}<br>"
        f"query: {html.escape(value(row, 'search_query'))}<br>"
        f"family: {html.escape(value(row, 'query_family'))}</td>"
        f"<td><b>{html.escape(value(row, 'asr_keyword_status'))}</b><br>"
        f"heard: <b>{html.escape(value(row, 'asr_keyword_text'))}</b><br>"
        f"time: {html.escape(asr_time)}<br>"
        f"segment:<br><span class='segment'>{html.escape(value(row, 'asr_keyword_segment_text'))}</span></td>"
        f"<td>{audio_tag(value(row, 'target_clip_path'), base, embed)}<br><span>{html.escape(target_time)}</span></td>"
        f"<td>{audio_tag(value(row, 'context_clip_path'), base, embed)}<br><span>{html.escape(context_time)}</span></td>"
        f"<td>{image_tag(value(row, 'spectrogram_path'), base, embed)}</td>"
        f"<td>{html.escape(status)}<br>"
        f"flags: {html.escape(value(row, 'quality_flags'))}<br>"
        f"official: {html.escape(value(row, 'official_filter_status'))}<br>"
        f"natural policy: {html.escape(value(row, 'natural_speech_policy'))}<br>"
        f"manual audit: {html.escape(value(row, 'manual_audit_status'))}<br>"
        f"duplicate group: {html.escape(value(row, 'duplicate_group_id'))}<br>"
        f"metadata: {html.escape(value(row, 'metadata_quality'))}</td>"
        "</tr>"
    )


def build_html(df: pd.DataFrame, out_path: Path, embed: bool) -> str:
    base = out_path.parent
    rows = [
        "<!doctype html>",
        "<meta charset='utf-8'>",
        "<title>YouTube Keyword Demo Review</title>",
        "<style>",
        "body{font-family:Arial,'Malgun Gothic',sans-serif;margin:18px;color:#222;background:#fafafa}",
        "h1{font-size:22px;margin:0 0 12px}",
        "pre{background:#fff;border:1px solid #ddd;padding:10px;white-space:pre-wrap}",
        "table{border-collapse:collapse;width:100%;background:white}",
        "th,td{border:1px solid #ddd;padding:7px;vertical-align:top;font-size:13px;line-height:1.35}",
        "th{background:#f1f3f5;position:sticky;top:0;z-index:1}",
        "audio{width:260px;max-width:100%}",
        ".spec{display:block;max-width:520px;width:100%;height:auto}",
        ".segment{display:block;max-width:360px}",
        ".accepted{background:#fff}",
        ".audit{background:#fff9e6}",
        ".rejected{background:#f8f8f8;color:#555}",
        ".missing{color:#a33;font-size:12px}",
        ".meta{min-width:260px}",
        "</style>",
        "<h1>YouTube Keyword Demo Review</h1>",
        "<p>Each row shows the ASR-supported keyword hit, target clip, context clip, spectrogram, and collection metadata. Media is embedded by default so the HTML can be moved without breaking audio or images.</p>",
        summary_block(df),
    ]
    if df.empty:
        rows.append("<p>No rows.</p>")
        return "\n".join(rows)
    rows.append(
        "<table><thead><tr>"
        "<th>ID / metadata</th><th>ASR evidence</th><th>Target audio</th>"
        "<th>Context audio</th><th>Spectrogram</th><th>Quality / audit</th>"
        "</tr></thead><tbody>"
    )
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        rows.append(row_html(row, idx, base, embed))
    rows.append("</tbody></table>")
    return "\n".join(rows)


def load_rows(args: argparse.Namespace) -> tuple[pd.DataFrame, Path | None, Path]:
    run_root = Path(args.run_root) if args.run_root else None
    manifest = Path(args.manifest) if args.manifest else None
    if manifest is None:
        if run_root is None:
            raise SystemExit("Provide --run-root or --manifest.")
        manifest = default_manifest(run_root, args.source)
    df = read_manifest(manifest)
    if args.accepted_only and "quality_status" in df.columns:
        df = df[df["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy()
    if args.keyword_slug and "keyword_slug" in df.columns:
        wanted = {item.strip() for item in args.keyword_slug.split(",") if item.strip()}
        df = df[df["keyword_slug"].fillna("").astype(str).isin(wanted)].copy()
    if args.limit:
        df = df.head(args.limit).copy()
    out_path = Path(args.out) if args.out else default_output(run_root, manifest)
    return df, run_root, out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a standalone keyword demo HTML from collected YouTube manifests.")
    parser.add_argument("--run-root", help="Keyword run root, e.g. data/youtube/keywords2/water_play/v1")
    parser.add_argument("--manifest", help="Explicit accepted/candidate manifest path.")
    parser.add_argument("--source", choices=["accepted", "candidates"], default="accepted", help="Manifest to use when --run-root is given.")
    parser.add_argument("--out", help="Output HTML path. Defaults to capture_audio_verified/demo.html for --run-root.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum rows to render.")
    parser.add_argument("--accepted-only", action="store_true", help="Filter to quality_status=accepted_auto.")
    parser.add_argument("--keyword-slug", default="", help="Comma-separated keyword_slug filter for combined manifests.")
    parser.add_argument("--link-media", action="store_true", help="Use file links instead of embedding base64 media.")
    args = parser.parse_args()

    df, _run_root, out_path = load_rows(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html(df, out_path, embed=not args.link_media)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"wrote demo html -> {out_path.resolve()}")
    print(f"rows: {len(df):,}")


if __name__ == "__main__":
    main()
