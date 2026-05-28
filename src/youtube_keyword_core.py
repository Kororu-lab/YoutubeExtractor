from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from nl_utils import read_table, write_table


SAMPLE_RATE = 16000
MAX_VIDEO_DURATION_SEC = 30 * 60
TARGET_PAD_SEC = 0.7
CONTEXT_HALF_SEC = 5.0

VIDEO_COLUMNS = [
    "video_id",
    "url",
    "webpage_url",
    "title",
    "uploader",
    "channel_id",
    "channel_url",
    "channel_handle",
    "upload_date",
    "duration",
    "view_count",
    "categories",
    "tags",
    "description_excerpt",
    "search_query",
    "query_family",
    "query_generator",
    "query_rank_score",
    "budget_weight",
    "requires_keyword_in_title",
    "keyword_in_metadata",
    "semantic_context",
    "natural_speech_likelihood",
    "keyword_context_likelihood",
    "official_like_risk",
    "search_rank",
    "discovery_batch",
    "discovered_at",
    "is_regular_video",
    "regular_video_reason",
    "official_filter_status",
    "official_filter_reason",
    "candidate_status",
    "metadata_json",
    "discovery_source",
    "metadata_quality",
    "scrapling_status",
    "scrapling_error",
    "policy_profile",
    "official_policy",
    "uncertain_official_policy",
    "natural_speech_policy",
    "accept_subtitle_only",
    "keyword",
    "keyword_slug",
    "keyword_variants",
    "keyword_queries",
    "transcript_text",
    "transcript_hydration_status",
    "transcript_source",
    "transcript_language",
    "transcript_keyword_status",
    "transcript_keyword_normalized",
    "transcript_keyword_start",
    "transcript_keyword_end",
    "transcript_keyword_cue_text",
    "transcript_keyword_cue_status",
    "target_likelihood_score",
    "target_likelihood_reason",
    "pre_download_evidence_type",
    "query_yield_prior",
    "download_decision_tier",
]

DOWNLOAD_COLUMNS = [
    "download_attempt_id",
    "video_id",
    "url",
    "title",
    "uploader",
    "channel_id",
    "search_query",
    "query_family",
    "query_generator",
    "query_rank_score",
    "budget_weight",
    "requires_keyword_in_title",
    "keyword_in_metadata",
    "semantic_context",
    "policy_profile",
    "official_policy",
    "natural_speech_policy",
    "discovery_source",
    "metadata_quality",
    "target_likelihood_score",
    "target_likelihood_reason",
    "pre_download_evidence_type",
    "query_yield_prior",
    "download_decision_tier",
    "download_status",
    "error_excerpt",
    "attempt_count",
    "last_attempt_at",
    "retry_after",
    "next_allowed_at",
    "audio_path",
    "audio_duration_sec",
    "collection_run_id",
    "keyword",
    "keyword_slug",
]

OFFICIAL_BLOCKLIST = [
    "공식",
    "official",
    "뉴스",
    "방송",
    "kbs",
    "knn",
    "mbc",
    "sbs",
    "jtbc",
    "ytn",
    "연합뉴스",
    "부산시",
    "구청",
    "시청",
    "관광공사",
    "visit busan",
    "홍보",
    "광고",
    "브랜드",
    "호텔",
    "협회",
    "재단",
    "공사",
    "b tv",
    "btv",
]

UNNATURAL_BLOCKLIST = [
    "뉴스",
    "방송",
    "공연",
    "콘서트",
    "라이브",
    "live",
    "cover",
    "노래",
    "music",
    "mv",
    "official",
    "홍보",
    "광고",
    "협찬",
    "tts",
    "드론",
    "drone",
]


@dataclass(frozen=True)
class KeywordConfig:
    keyword: str
    variants: list[str]
    queries: list[str]
    slug: str
    base_dir: Path
    namespace: str = "v1"
    policy_profile: str = "strict_default"
    official_policy: str = "strict_pass_only"
    uncertain_official_policy: str = "reject"
    natural_speech_policy: str = "strict"
    accept_subtitle_only: bool = False

    @property
    def run_root(self) -> Path:
        return self.base_dir / self.slug / self.namespace

    @property
    def manifest_dir(self) -> Path:
        return self.run_root / "manifests"

    @property
    def capture_dir(self) -> Path:
        return self.run_root / "capture_audio_verified"

    @property
    def tmp_dir(self) -> Path:
        return self.run_root / "tmp"

    @property
    def cooldown_path(self) -> Path:
        return self.run_root / "download_cooldown.json"

    @property
    def videos_path(self) -> Path:
        return self.manifest_dir / "videos.parquet"

    @property
    def attempts_path(self) -> Path:
        return self.manifest_dir / "download_attempts.parquet"

    @property
    def candidates_path(self) -> Path:
        return self.manifest_dir / "audio_verified_keyword_candidates.parquet"

    @property
    def accepted_path(self) -> Path:
        return self.manifest_dir / "accepted.parquet"

    @property
    def query_feedback_path(self) -> Path:
        return self.manifest_dir / "query_feedback.parquet"

    @property
    def review_path(self) -> Path:
        return self.capture_dir / "review.html"

    @property
    def config_path(self) -> Path:
        return self.run_root / "keyword_config.json"

    def ensure_dirs(self) -> None:
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def keyword_json(self) -> dict[str, object]:
        return {
            "keyword": self.keyword,
            "keyword_slug": self.slug,
            "keyword_variants": self.variants,
            "queries": self.queries,
            "base_dir": str(self.base_dir),
            "namespace": self.namespace,
            "policy_profile": self.policy_profile,
            "official_policy": self.official_policy,
            "uncertain_official_policy": self.uncertain_official_policy,
            "natural_speech_policy": self.natural_speech_policy,
            "accept_subtitle_only": self.accept_subtitle_only,
            "run_root": str(self.run_root),
            "created_or_updated_at": now_iso(),
        }

    def write_config(self) -> None:
        self.ensure_dirs()
        self.config_path.write_text(json.dumps(self.keyword_json(), ensure_ascii=False, indent=2), encoding="utf-8")


def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def json_dumps(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return "{}"


def json_loads(value: object) -> dict[str, object]:
    text = clean_text(value)
    if not text:
        return {}
    try:
        loaded = json.loads(text)
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def slugify_keyword(keyword: str) -> str:
    asciiish = re.sub(r"[^A-Za-z0-9_.-]+", "_", keyword).strip("_").lower()
    if asciiish:
        return asciiish[:48]
    return f"keyword_{hashlib.md5(keyword.encode('utf-8')).hexdigest()[:10]}"


def unique_values(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        text = clean_text(value)
        if text and text not in out:
            out.append(text)
    return out


def norm_hangul(value: object) -> str:
    return "".join(ch for ch in clean_text(value) if "\uac00" <= ch <= "\ud7a3")


def crosswalk_keyword_status(text: str, config: KeywordConfig) -> tuple[str, str]:
    normalized = norm_hangul(text)
    if not normalized:
        return "no_speech_text", ""
    raw = clean_text(text)
    # Do not collapse spaces for 횡단로. Otherwise "횡단 로드트립" becomes
    # "횡단로드트립" and is incorrectly treated as the target word.
    exact = clean_text(config.keyword)
    variants = [clean_text(value) for value in config.variants if clean_text(value)]
    suffix = r"(?:$|[^가-힣]|[은는이가을를에도와과로부터까지죠요지])"
    if exact and re.search(re.escape(exact) + suffix, raw):
        return "keyword_exact", normalized
    # Faster-Whisper sometimes splits the target as "횡단 로". Keep the same
    # suffix guard so "횡단 로드트립" is still rejected.
    if exact == "횡단로" and re.search(r"횡단\s+로" + suffix, raw):
        return "keyword_exact", normalized
    for variant in variants:
        if variant != exact and re.search(re.escape(variant) + suffix, raw):
            return "keyword_variant", normalized
        if variant in {"횡단노", "횡달로", "행단로", "헹단로"}:
            head, tail = variant[:-1], variant[-1]
            if re.search(re.escape(head) + r"\s+" + re.escape(tail) + suffix, raw):
                return "keyword_variant", normalized
    return "keyword_absent", normalized


def keyword_status(text: str, config: KeywordConfig) -> tuple[str, str]:
    if config.slug == "crosswalk_road":
        return crosswalk_keyword_status(text, config)
    normalized = norm_hangul(text)
    if not normalized:
        return "no_speech_text", ""
    keyword_norm = norm_hangul(config.keyword)
    if keyword_norm and keyword_norm in normalized:
        return "keyword_exact", normalized
    for variant in config.variants:
        variant_norm = norm_hangul(variant)
        if variant_norm and variant_norm != keyword_norm and variant_norm in normalized:
            return "keyword_variant", normalized
    return "keyword_absent", normalized


def keyword_in_metadata(info: dict[str, object], config: KeywordConfig) -> bool:
    text = norm_hangul(
        " ".join(
            clean_text(info.get(key))
            for key in ["title", "description", "description_excerpt", "uploader", "channel"]
        )
    )
    if not text:
        return False
    for value in [config.keyword, *config.variants]:
        normalized = norm_hangul(value)
        if normalized and normalized in text:
            return True
    return False


def row_keyword_in_metadata(row: pd.Series | dict[str, object]) -> bool:
    data = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    text = norm_hangul(
        " ".join(
            clean_text(data.get(key))
            for key in ["title", "description", "description_excerpt", "uploader", "channel", "channel_handle"]
        )
    )
    if not text:
        return False
    values = [clean_text(data.get("keyword"))]
    raw_variants = clean_text(data.get("keyword_variants"))
    if raw_variants:
        try:
            decoded = json.loads(raw_variants)
            if isinstance(decoded, list):
                values.extend(clean_text(item) for item in decoded)
        except Exception:
            values.extend(raw_variants.replace("[", "").replace("]", "").replace('"', "").split(","))
    for value in values:
        normalized = norm_hangul(value)
        if normalized and normalized in text:
            return True
    return False


def keyword_values_from_row(row: pd.Series | dict[str, object]) -> list[str]:
    data = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    values = [clean_text(data.get("keyword"))]
    raw_variants = clean_text(data.get("keyword_variants"))
    if raw_variants:
        try:
            decoded = json.loads(raw_variants)
            if isinstance(decoded, list):
                values.extend(clean_text(item) for item in decoded)
        except Exception:
            values.extend(raw_variants.replace("[", "").replace("]", "").replace('"', "").split(","))
    return unique_values(value for value in values if clean_text(value))


def row_field_text(row: pd.Series | dict[str, object], field: str) -> str:
    data = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    if field == "metadata_json":
        loaded = json_loads(data.get("metadata_json"))
        return " ".join(clean_text(loaded.get(key)) for key in ["title", "description", "uploader", "channel"])
    return clean_text(data.get(field))


def row_keyword_evidence(row: pd.Series | dict[str, object]) -> tuple[str, list[str]]:
    values = [norm_hangul(value) for value in keyword_values_from_row(row)]
    values = [value for value in values if value]
    if not values:
        return "none", []
    field_groups = [
        ("subtitle_keyword", ["subtitle_text", "caption_text", "transcript_text", "asr_keyword_segment_text"]),
        ("description_keyword", ["description_excerpt", "description"]),
        ("title_keyword", ["title"]),
        ("metadata_keyword", ["metadata_json"]),
    ]
    hits: list[str] = []
    evidence = "none"
    for evidence_type, fields in field_groups:
        for field in fields:
            text = norm_hangul(row_field_text(row, field))
            if text and any(value in text for value in values):
                hits.append(field)
                if evidence == "none":
                    evidence = evidence_type
        if evidence != "none":
            break
    if evidence == "none" and row_keyword_in_metadata(row):
        evidence = "metadata_keyword"
        hits.append("metadata")
    return evidence, unique_values(hits)


def contains_any(text: str, tokens: Iterable[str]) -> list[str]:
    lowered = text.casefold()
    return [token for token in tokens if token.casefold() in lowered]


def stable_cell(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    if isinstance(value, (dict, list, tuple, set)):
        return json_dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def stable_table_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(stable_cell)
    return out


def write_frame(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    stable = stable_table_frame(df)
    written = write_table(stable, path)
    stable.to_csv(written.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    return stable


def read_optional(path: Path) -> pd.DataFrame:
    if not path.exists() and not path.with_suffix(".csv").exists():
        return pd.DataFrame()
    return read_table(path)


QUERY_META_COLUMNS = [
    "query_family",
    "query_generator",
    "query_rank_score",
    "budget_weight",
    "requires_keyword_in_title",
    "semantic_context",
    "natural_speech_likelihood",
    "keyword_context_likelihood",
    "official_like_risk",
    "policy_profile",
    "official_policy",
    "uncertain_official_policy",
    "natural_speech_policy",
    "accept_subtitle_only",
]


def config_policy_columns(config: KeywordConfig) -> dict[str, object]:
    return {
        "policy_profile": config.policy_profile,
        "official_policy": config.official_policy,
        "uncertain_official_policy": config.uncertain_official_policy,
        "natural_speech_policy": config.natural_speech_policy,
        "accept_subtitle_only": "true" if config.accept_subtitle_only else "false",
    }


def normalize_query_rows(queries: object, config: KeywordConfig) -> list[dict[str, object]]:
    if isinstance(queries, pd.DataFrame):
        raw_rows = queries.to_dict("records")
    else:
        raw_rows = list(queries or [])
    rows: list[dict[str, object]] = []
    for item in raw_rows:
        if isinstance(item, dict):
            query = clean_text(item.get("query") or item.get("search_query"))
            row = dict(item)
        else:
            query = clean_text(item)
            row = {}
        if not query:
            continue
        out = {
            "query": query,
            "query_family": clean_text(row.get("query_family")) or "manual",
            "query_generator": clean_text(row.get("query_generator")) or "manual_config",
            "query_rank_score": row.get("query_rank_score", ""),
            "budget_weight": row.get("budget_weight", ""),
            "requires_keyword_in_title": clean_text(row.get("requires_keyword_in_title")) or "true",
            "semantic_context": clean_text(row.get("semantic_context")),
            "natural_speech_likelihood": row.get("natural_speech_likelihood", ""),
            "keyword_context_likelihood": row.get("keyword_context_likelihood", ""),
            "official_like_risk": row.get("official_like_risk", ""),
        }
        out.update({key: row.get(key, value) for key, value in config_policy_columns(config).items()})
        rows.append(out)
    return rows


def apply_query_metadata(row: dict[str, object], query_row: dict[str, object], config: KeywordConfig) -> dict[str, object]:
    out = dict(row)
    out["search_query"] = clean_text(query_row.get("query")) or clean_text(out.get("search_query"))
    for col in QUERY_META_COLUMNS:
        value = query_row.get(col, "")
        if value == "" and col in config_policy_columns(config):
            value = config_policy_columns(config)[col]
        out[col] = value
    out["keyword_in_metadata"] = "true" if keyword_in_metadata(out, config) else "false"
    return out


def download_allowed_official_statuses(config: KeywordConfig) -> set[str]:
    if config.official_policy == "strict_pass_only":
        return {"pass"}
    if config.official_policy in {"audit_uncertain_channel", "allow_personal_commentary"}:
        return {"pass", "uncertain_official_status"}
    if config.official_policy == "audit_official_like":
        return {"pass", "uncertain_official_status", "reject"}
    return {"pass"}


def allow_org_filter_download(config: KeywordConfig) -> bool:
    return config.official_policy == "audit_official_like"


def add_keyword_columns(df: pd.DataFrame, config: KeywordConfig) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["keyword"] = config.keyword
    out["keyword_slug"] = config.slug
    out["keyword_variants"] = json.dumps(config.variants, ensure_ascii=False)
    out["keyword_queries"] = json.dumps(config.queries, ensure_ascii=False)
    for key, value in config_policy_columns(config).items():
        if key not in out.columns:
            out[key] = value
    return out


def normalize_video_frame(df: pd.DataFrame, config: KeywordConfig) -> pd.DataFrame:
    out = add_keyword_columns(df, config)
    for col in VIDEO_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    if "video_id" in out.columns:
        out = out[out["video_id"].fillna("").astype(str).ne("")].copy()
        out = out.drop_duplicates("video_id", keep="first")
    return out[VIDEO_COLUMNS + [col for col in out.columns if col not in VIDEO_COLUMNS]].reset_index(drop=True)


def normalize_attempts_frame(df: pd.DataFrame, config: KeywordConfig) -> pd.DataFrame:
    out = add_keyword_columns(df, config)
    for col in DOWNLOAD_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    for col in DOWNLOAD_COLUMNS:
        out[col] = out[col].map(stable_cell)
    return out[DOWNLOAD_COLUMNS + [col for col in out.columns if col not in DOWNLOAD_COLUMNS]].reset_index(drop=True)


def require_yt_dlp():
    try:
        import yt_dlp
    except Exception as exc:
        raise RuntimeError("yt-dlp is required. Install with uv pip install yt-dlp") from exc
    return yt_dlp


def ffmpeg_path() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError("ffmpeg not available; install imageio-ffmpeg or system ffmpeg")


def ydl_opts(skip_download: bool = True) -> dict[str, object]:
    return {
        "quiet": True,
        "no_warnings": True,
        "skip_download": skip_download,
        "ignoreerrors": True,
        "noplaylist": True,
        "extract_flat": False,
    }


def video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def list_to_text(value: object) -> str:
    if isinstance(value, list):
        return "|".join(clean_text(item) for item in value if clean_text(item))
    return clean_text(value)


def finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def parse_duration_sec(value: object) -> float | None:
    text = clean_text(value)
    if not text:
        return None
    parts = text.split(":")
    if not all(part.isdigit() for part in parts):
        return None
    total = 0
    for part in parts:
        total = total * 60 + int(part)
    return float(total)


def text_json_unescape(value: str) -> str:
    if not value:
        return ""
    try:
        return json.loads(f'"{value}"')
    except Exception:
        return html.unescape(value)


def is_regular_video(info: dict[str, object]) -> tuple[bool, str]:
    duration = finite_float(info.get("duration")) or 0.0
    url = clean_text(info.get("webpage_url") or info.get("url"))
    live_status = clean_text(info.get("live_status"))
    if duration <= 0:
        return False, "missing_duration"
    if duration > MAX_VIDEO_DURATION_SEC:
        return False, "duration_gt_30min"
    if "/shorts/" in url or duration <= 65:
        return False, "shorts_or_too_short"
    if live_status and live_status not in {"not_live", "was_live"}:
        return False, f"live_status:{live_status}"
    if bool(info.get("is_live")):
        return False, "is_live"
    return True, "regular_video"


def official_filter(info: dict[str, object]) -> tuple[str, str]:
    text = " ".join(
        clean_text(info.get(key))
        for key in [
            "uploader",
            "channel",
            "title",
            "description",
            "channel_id",
            "uploader_id",
            "channel_url",
            "uploader_url",
        ]
    )
    verified = bool(info.get("channel_is_verified") or info.get("uploader_verified") or info.get("creator_verified"))
    if verified:
        return "reject", "verified_channel"
    hits = contains_any(text, OFFICIAL_BLOCKLIST)
    if hits:
        return "reject", "blocklist:" + ",".join(hits[:5])
    channel = clean_text(info.get("channel") or info.get("uploader"))
    if re.search(r"(tv|뉴스|방송|신문|일보|official)$", channel.casefold()):
        return "uncertain_official_status", "organization_like_channel_name"
    return "pass", ""


def natural_speech_filter(title: object, transcript: object = "") -> tuple[str, str]:
    text = f"{clean_text(title)} {clean_text(transcript)}"
    hits = contains_any(text, UNNATURAL_BLOCKLIST)
    if hits:
        return "reject", "unnatural_blocklist:" + ",".join(hits[:5])
    return "pass", ""


def candidate_status_for(regular: bool, official_status: str, config: KeywordConfig) -> str:
    if not regular:
        return "rejected_metadata"
    return "candidate" if official_status in download_allowed_official_statuses(config) else "rejected_metadata"


def video_record(info: dict[str, object], query: str, search_rank: int, discovery_batch: str, discovered_at: str, config: KeywordConfig) -> dict[str, object]:
    video_id = clean_text(info.get("id") or info.get("video_id"))
    webpage_url = clean_text(info.get("webpage_url") or info.get("url") or video_url(video_id))
    description = clean_text(info.get("description"))
    regular, regular_reason = is_regular_video({**info, "webpage_url": webpage_url})
    official_status, official_reason = official_filter(info)
    return {
        "video_id": video_id,
        "url": webpage_url,
        "webpage_url": webpage_url,
        "title": clean_text(info.get("title")),
        "uploader": clean_text(info.get("uploader") or info.get("channel")),
        "channel_id": clean_text(info.get("channel_id") or info.get("uploader_id")),
        "channel_url": clean_text(info.get("channel_url") or info.get("uploader_url")),
        "channel_handle": clean_text(info.get("channel") or info.get("uploader_id")),
        "upload_date": clean_text(info.get("upload_date")),
        "duration": info.get("duration") if info.get("duration") is not None else "",
        "view_count": info.get("view_count") if info.get("view_count") is not None else "",
        "categories": list_to_text(info.get("categories")),
        "tags": list_to_text(info.get("tags")),
        "description_excerpt": description[:500],
        "search_query": query,
        "search_rank": search_rank,
        "discovery_batch": discovery_batch,
        "discovered_at": discovered_at,
        "is_regular_video": "true" if regular else "false",
        "regular_video_reason": regular_reason,
        "official_filter_status": official_status,
        "official_filter_reason": official_reason,
        "candidate_status": candidate_status_for(regular, official_status, config),
        "metadata_json": json_dumps(info),
        "keyword_in_metadata": "true" if keyword_in_metadata(info, config) else "false",
        **config_policy_columns(config),
    }


def hydrated_metadata_patch(row_data: dict[str, object]) -> dict[str, object]:
    url = clean_text(row_data.get("url") or row_data.get("webpage_url"))
    if not url:
        return {"metadata_hydration_status": "missing_url"}
    yt_dlp = require_yt_dlp()
    try:
        with yt_dlp.YoutubeDL(ydl_opts(skip_download=True)) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except Exception as exc:
        return {"metadata_hydration_status": f"error:{type(exc).__name__}"}
    if not info:
        return {"metadata_hydration_status": "empty_metadata"}
    official_status, official_reason = official_filter(info)
    description = clean_text(info.get("description"))
    webpage_url = clean_text(info.get("webpage_url") or info.get("url") or url)
    return {
        "video_id": clean_text(info.get("id")) or clean_text(row_data.get("video_id")),
        "url": webpage_url,
        "webpage_url": webpage_url,
        "title": clean_text(info.get("title")) or clean_text(row_data.get("title")),
        "uploader": clean_text(info.get("uploader") or info.get("channel")) or clean_text(row_data.get("uploader")),
        "channel_id": clean_text(info.get("channel_id") or info.get("uploader_id")) or clean_text(row_data.get("channel_id")),
        "channel_url": clean_text(info.get("channel_url") or info.get("uploader_url")) or clean_text(row_data.get("channel_url")),
        "channel_handle": clean_text(info.get("channel") or info.get("uploader_id")) or clean_text(row_data.get("channel_handle")),
        "upload_date": clean_text(info.get("upload_date")) or clean_text(row_data.get("upload_date")),
        "duration": info.get("duration") if info.get("duration") is not None else row_data.get("duration"),
        "view_count": info.get("view_count") if info.get("view_count") is not None else row_data.get("view_count"),
        "categories": list_to_text(info.get("categories")) or clean_text(row_data.get("categories")),
        "tags": list_to_text(info.get("tags")) or clean_text(row_data.get("tags")),
        "description_excerpt": description[:500] or clean_text(row_data.get("description_excerpt")),
        "official_filter_status": official_status,
        "official_filter_reason": official_reason,
        "metadata_json": json_dumps(info),
        "metadata_hydration_status": "ok",
    }


def clean_caption_text(text: str) -> str:
    text = html.unescape(clean_text(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[^\]]{1,40}\]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_vtt_text(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        line = clean_text(raw)
        if not line:
            continue
        if line.upper().startswith("WEBVTT") or line.upper().startswith("NOTE"):
            continue
        if "-->" in line or re.fullmatch(r"\d+", line):
            continue
        if re.match(r"^(Kind|Language):", line, flags=re.IGNORECASE):
            continue
        lines.append(clean_caption_text(line))
    return clean_caption_text(" ".join(line for line in lines if line))


def parse_vtt_timestamp(value: str) -> float | None:
    value = clean_text(value).replace(",", ".")
    match = re.match(r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?", value)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    millis = int((match.group(4) or "0").ljust(3, "0")[:3])
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def parse_vtt_cues(text: str) -> list[dict[str, object]]:
    cues: list[dict[str, object]] = []
    current_start: float | None = None
    current_end: float | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_start, current_end, current_lines
        if current_start is not None and current_end is not None and current_lines:
            cue_text = clean_caption_text(" ".join(current_lines))
            if cue_text:
                cues.append({"start": current_start, "end": current_end, "text": cue_text})
        current_start = None
        current_end = None
        current_lines = []

    for raw in text.splitlines():
        line = clean_text(raw)
        if not line:
            flush()
            continue
        if line.upper().startswith("WEBVTT") or line.upper().startswith("NOTE"):
            continue
        if "-->" in line:
            flush()
            left, right = line.split("-->", 1)
            current_start = parse_vtt_timestamp(left.strip())
            current_end = parse_vtt_timestamp(right.strip().split()[0])
            continue
        if re.fullmatch(r"\d+", line) or re.match(r"^(Kind|Language):", line, flags=re.IGNORECASE):
            continue
        if current_start is not None and current_end is not None:
            current_lines.append(line)
    flush()
    return cues


def parse_json3_text(text: str) -> str:
    try:
        data = json.loads(text)
    except Exception:
        return ""
    parts: list[str] = []
    for event in data.get("events") or []:
        for seg in event.get("segs") or []:
            value = clean_text(seg.get("utf8"))
            if value:
                parts.append(value)
    return clean_caption_text(" ".join(parts))


def parse_json3_cues(text: str) -> list[dict[str, object]]:
    try:
        data = json.loads(text)
    except Exception:
        return []
    cues: list[dict[str, object]] = []
    for event in data.get("events") or []:
        start_ms = event.get("tStartMs")
        if start_ms is None:
            continue
        duration_ms = event.get("dDurationMs") or 0
        parts: list[str] = []
        for seg in event.get("segs") or []:
            value = clean_text(seg.get("utf8"))
            if value:
                parts.append(value)
        cue_text = clean_caption_text(" ".join(parts))
        if cue_text:
            start = float(start_ms) / 1000.0
            end = start + max(float(duration_ms) / 1000.0, 0.2)
            cues.append({"start": start, "end": end, "text": cue_text})
    return cues


def parse_caption_payload(text: str, ext: str) -> str:
    ext = clean_text(ext).casefold()
    if ext == "json3":
        return parse_json3_text(text)
    if ext in {"vtt", "webvtt"}:
        return parse_vtt_text(text)
    if ext in {"srv1", "srv2", "srv3", "ttml", "xml"}:
        return clean_caption_text(text)
    return parse_vtt_text(text)


def parse_caption_cues(text: str, ext: str) -> list[dict[str, object]]:
    ext = clean_text(ext).casefold()
    if ext == "json3":
        return parse_json3_cues(text)
    if ext in {"vtt", "webvtt"}:
        return parse_vtt_cues(text)
    return []


def first_keyword_cue(cues: list[dict[str, object]], config: KeywordConfig) -> dict[str, object]:
    for cue in cues:
        status, normalized = keyword_status(clean_text(cue.get("text")), config)
        if status in {"keyword_exact", "keyword_variant"}:
            return {
                "transcript_keyword_start": round(float(cue.get("start") or 0.0), 6),
                "transcript_keyword_end": round(float(cue.get("end") or 0.0), 6),
                "transcript_keyword_cue_text": clean_text(cue.get("text"))[:500],
                "transcript_keyword_cue_status": status,
                "transcript_keyword_normalized": normalized[:500],
            }
    return {}


def fetch_text_url(url: str, timeout: int = 20) -> str:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=timeout) as response:
        raw = response.read()
    for encoding in ["utf-8", "utf-8-sig", "cp949"]:
        try:
            return raw.decode(encoding)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def iter_caption_choices(info: dict[str, object]) -> Iterable[tuple[str, str, dict[str, object]]]:
    language_order = ["ko", "ko-KR", "ko-orig"]
    for source_name, source in [("manual_subtitle", info.get("subtitles") or {}), ("automatic_caption", info.get("automatic_captions") or {})]:
        if not isinstance(source, dict):
            continue
        keys = list(source.keys())
        ordered_keys = [key for key in language_order if key in source]
        ordered_keys.extend(key for key in keys if clean_text(key).casefold().startswith("ko") and key not in ordered_keys)
        for language in ordered_keys:
            entries = source.get(language) or []
            if not isinstance(entries, list):
                continue
            preferred = sorted(
                [entry for entry in entries if isinstance(entry, dict) and clean_text(entry.get("url"))],
                key=lambda item: {"vtt": 0, "json3": 1, "srv3": 2, "ttml": 3}.get(clean_text(item.get("ext")).casefold(), 9),
            )
            for entry in preferred:
                yield source_name, language, entry


def transcript_hydration_patch(row_data: dict[str, object], config: KeywordConfig, timeout: int = 20) -> dict[str, object]:
    url = clean_text(row_data.get("url") or row_data.get("webpage_url"))
    if not url:
        return {"transcript_hydration_status": "missing_url"}
    yt_dlp = require_yt_dlp()
    try:
        with yt_dlp.YoutubeDL(ydl_opts(skip_download=True)) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except Exception as exc:
        return {"transcript_hydration_status": f"metadata_error:{type(exc).__name__}"}
    if not info:
        return {"transcript_hydration_status": "empty_metadata"}
    last_error = ""
    for source_name, language, entry in iter_caption_choices(info):
        try:
            payload = fetch_text_url(clean_text(entry.get("url")), timeout=timeout)
            transcript = parse_caption_payload(payload, clean_text(entry.get("ext")))
            cues = parse_caption_cues(payload, clean_text(entry.get("ext")))
        except Exception as exc:
            last_error = f"{type(exc).__name__}:{str(exc)[:120]}"
            continue
        if not transcript:
            continue
        status, normalized = keyword_status(transcript, config)
        cue_patch = first_keyword_cue(cues, config) if status in {"keyword_exact", "keyword_variant"} else {}
        return {
            "transcript_text": transcript[:20000],
            "transcript_hydration_status": "ok",
            "transcript_source": source_name,
            "transcript_language": language,
            "transcript_keyword_status": status,
            "transcript_keyword_normalized": normalized[:500],
            "metadata_json": json_dumps(info),
            **cue_patch,
        }
    status = "no_korean_caption"
    if last_error:
        status = f"caption_error:{last_error}"
    return {
        "transcript_hydration_status": status,
        "transcript_source": "",
        "transcript_language": "",
        "transcript_keyword_status": "keyword_absent",
        "transcript_keyword_normalized": "",
    }


def fetch_scrapling_html(url: str, timeout: int, use_stealth: bool = False) -> tuple[str, str, str]:
    try:
        if use_stealth:
            from scrapling.fetchers import StealthyFetcher

            page = StealthyFetcher.fetch(url, headless=True, network_idle=True, timeout=timeout * 1000)
        else:
            from scrapling.fetchers import Fetcher

            page = Fetcher.get(url, timeout=timeout)
        body = clean_text(getattr(page, "html_content", "") or getattr(page, "body", "") or getattr(page, "text", ""))
        status = clean_text(getattr(page, "status", "") or getattr(page, "status_code", ""))
        return body, "ok" if body else "empty_response", status
    except Exception as exc:
        return "", f"error:{type(exc).__name__}", str(exc)[:500]


def extract_balanced_json(text: str, start: int) -> str:
    if start < 0 or start >= len(text) or text[start] != "{":
        return ""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""


def iter_video_renderers(text: str) -> Iterable[dict[str, object]]:
    for marker in re.finditer(r'"videoRenderer":\{', text):
        raw = extract_balanced_json(text, marker.end() - 1)
        if not raw:
            continue
        try:
            loaded = json.loads(raw)
        except Exception:
            continue
        if isinstance(loaded, dict):
            yield loaded


def first_text(value: object) -> str:
    if isinstance(value, dict):
        simple = clean_text(value.get("simpleText"))
        if simple:
            return simple
        runs = value.get("runs")
        if isinstance(runs, list):
            return "".join(clean_text(item.get("text")) for item in runs if isinstance(item, dict))
    if isinstance(value, list):
        return " ".join(first_text(item) for item in value if first_text(item)).strip()
    return clean_text(value)


def first_key(value: object, key: str) -> object:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = first_key(item, key)
            if found not in (None, ""):
                return found
    elif isinstance(value, list):
        for item in value:
            found = first_key(item, key)
            if found not in (None, ""):
                return found
    return None


def row_from_video_renderer(renderer: dict[str, object], query: str, rank: int, discovery_batch: str, discovered_at: str, config: KeywordConfig) -> dict[str, object] | None:
    video_id = clean_text(renderer.get("videoId"))
    if not video_id:
        return None
    duration_text = first_text(renderer.get("lengthText")) or first_text(first_key(renderer, "text"))
    info = {
        "id": video_id,
        "webpage_url": video_url(video_id),
        "url": video_url(video_id),
        "title": first_text(renderer.get("title")),
        "uploader": first_text(renderer.get("ownerText")) or first_text(renderer.get("shortBylineText")),
        "channel": first_text(renderer.get("ownerText")) or first_text(renderer.get("shortBylineText")),
        "channel_id": clean_text(first_key(renderer.get("ownerText"), "browseId") or first_key(renderer.get("shortBylineText"), "browseId")),
        "duration": parse_duration_sec(duration_text),
        "view_count": None,
        "description": first_text(renderer.get("detailedMetadataSnippets")),
    }
    view_text = first_text(renderer.get("viewCountText"))
    view_digits = re.sub(r"[^0-9]+", "", view_text)
    if view_digits:
        try:
            info["view_count"] = int(view_digits)
        except Exception:
            pass
    row = video_record(info, query, rank, discovery_batch, discovered_at, config)
    row.update({"discovery_source": "scrapling_youtube_search", "metadata_quality": "scrapling_search_snippet", "scrapling_status": "ok", "scrapling_error": ""})
    return row


def parse_youtube_search_html(text: str, query: str, discovery_batch: str, discovered_at: str, limit: int, config: KeywordConfig) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for renderer in iter_video_renderers(text):
        row = row_from_video_renderer(renderer, query, len(rows) + 1, discovery_batch, discovered_at, config)
        if row is None:
            continue
        video_id = clean_text(row.get("video_id"))
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)
        rows.append(row)
        if len(rows) >= limit:
            return rows
    for match in re.finditer(r'"videoId":"([A-Za-z0-9_-]{11})"', text):
        video_id = match.group(1)
        if video_id in seen:
            continue
        seen.add(video_id)
        window = text[max(0, match.start() - 1500) : min(len(text), match.start() + 9000)]
        title = ""
        title_match = re.search(r'"title":\{"runs":\[\{"text":"(.*?)"\}', window) or re.search(r'"title":\{"simpleText":"(.*?)"\}', window)
        if title_match:
            title = text_json_unescape(title_match.group(1))
        uploader = ""
        owner_match = re.search(r'"ownerText":\{"runs":\[\{"text":"(.*?)"', window) or re.search(r'"shortBylineText":\{"runs":\[\{"text":"(.*?)"', window)
        if owner_match:
            uploader = text_json_unescape(owner_match.group(1))
        channel_id = ""
        channel_match = re.search(r'"browseId":"(UC[A-Za-z0-9_-]{20,})"', window)
        if channel_match:
            channel_id = channel_match.group(1)
        duration_text = ""
        duration_match = re.search(r'"lengthText":\{"accessibility":.*?"simpleText":"([^"]+)"', window) or re.search(r'"lengthText":\{"simpleText":"([^"]+)"', window)
        if duration_match:
            duration_text = text_json_unescape(duration_match.group(1))
        info = {
            "id": video_id,
            "webpage_url": video_url(video_id),
            "url": video_url(video_id),
            "title": title,
            "uploader": uploader,
            "channel": uploader,
            "channel_id": channel_id,
            "duration": parse_duration_sec(duration_text),
            "description": "",
        }
        row = video_record(info, query, len(rows) + 1, discovery_batch, discovered_at, config)
        row.update({"discovery_source": "scrapling_youtube_search", "metadata_quality": "scrapling_search_snippet", "scrapling_status": "ok", "scrapling_error": ""})
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def discover_scrapling(config: KeywordConfig, queries: list[str], search_limit: int, append: bool, timeout: int, stealth: bool, sleep_between_queries: float, discovery_batch: str = "") -> pd.DataFrame:
    config.ensure_dirs()
    existing = read_optional(config.videos_path) if append else pd.DataFrame()
    rows = existing.to_dict("records") if not existing.empty else []
    seen = set(existing["video_id"].fillna("").astype(str).tolist()) if "video_id" in existing.columns else set()
    batch = discovery_batch or now_stamp()
    discovered_at = now_iso()
    for query_row in normalize_query_rows(queries, config):
        query = clean_text(query_row.get("query"))
        url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        body, status, err = fetch_scrapling_html(url, timeout, stealth)
        new_rows = parse_youtube_search_html(body, query, batch, discovered_at, search_limit, config) if body else []
        added = 0
        for row in new_rows:
            row = apply_query_metadata(row, query_row, config)
            video_id = clean_text(row.get("video_id"))
            if not video_id or video_id in seen:
                continue
            seen.add(video_id)
            rows.append(row)
            added += 1
        if not new_rows and status != "ok":
            print(f"scrapling discover query={query!r} status={status} detail={err[:160]}")
        print(f"scrapling query={query!r} added={added:,} total={len(rows):,}")
        if sleep_between_queries > 0:
            time.sleep(sleep_between_queries)
    out = normalize_video_frame(pd.DataFrame.from_records(rows), config)
    write_frame(out, config.videos_path)
    summarize_query_feedback(config)
    print(f"wrote {len(out):,} discovered videos -> {config.videos_path}")
    if len(out):
        print(out.groupby(["candidate_status", "official_filter_status", "discovery_source"], dropna=False).size().to_string())
    return out


def discover_ytdlp(config: KeywordConfig, queries: list[str], search_limit: int, append: bool, sleep_between_queries: float, discovery_batch: str = "") -> pd.DataFrame:
    config.ensure_dirs()
    existing = read_optional(config.videos_path) if append else pd.DataFrame()
    rows = existing.to_dict("records") if not existing.empty else []
    seen = set(existing["video_id"].fillna("").astype(str).tolist()) if "video_id" in existing.columns else set()
    yt_dlp = require_yt_dlp()
    batch = discovery_batch or now_stamp()
    discovered_at = now_iso()
    opts = ydl_opts(skip_download=True)
    opts["extract_flat"] = "in_playlist"
    with yt_dlp.YoutubeDL(opts) as ydl:
        for query_row in normalize_query_rows(queries, config):
            query = clean_text(query_row.get("query"))
            search = f"ytsearch{int(search_limit)}:{query}"
            try:
                info = ydl.extract_info(search, download=False) or {}
            except Exception as exc:
                print(f"yt-dlp discover query={query!r} error={type(exc).__name__}:{str(exc)[:160]}")
                continue
            added = 0
            for rank, entry in enumerate(info.get("entries") or [], 1):
                if not entry:
                    continue
                video_id = clean_text(entry.get("id"))
                if not video_id or video_id in seen:
                    continue
                seen.add(video_id)
                row = video_record(entry, query, rank, batch, discovered_at, config)
                row = apply_query_metadata(row, query_row, config)
                row.update({"discovery_source": "yt_dlp_flat_search", "metadata_quality": "yt_dlp_search_snippet", "scrapling_status": "", "scrapling_error": ""})
                rows.append(row)
                added += 1
            print(f"yt-dlp query={query!r} added={added:,} total={len(rows):,}")
            if sleep_between_queries > 0:
                time.sleep(sleep_between_queries)
    out = normalize_video_frame(pd.DataFrame.from_records(rows), config)
    write_frame(out, config.videos_path)
    summarize_query_feedback(config)
    print(f"wrote {len(out):,} discovered videos -> {config.videos_path}")
    if len(out):
        print(out.groupby(["candidate_status", "official_filter_status", "discovery_source"], dropna=False).size().to_string())
    return out


def classify_download_error(text: str) -> str:
    lowered = text.casefold()
    if "not a bot" in lowered or "sign in to confirm" in lowered or "confirm you're not" in lowered:
        return "bot_gate"
    if "429" in lowered or "too many requests" in lowered or "rate limit" in lowered:
        return "rate_limited"
    if any(token in lowered for token in ["private video", "unavailable", "removed", "copyright", "members-only", "has been terminated"]):
        return "unavailable"
    if "duration_gt_30min" in lowered:
        return "too_long"
    if "ffmpeg" in lowered or "subprocess" in lowered:
        return "ffmpeg_failed"
    return "unknown_error"


def parse_iso(value: object) -> datetime | None:
    text = clean_text(value)
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def cooldown_until(status: str, min_hours: float, max_hours: float) -> str:
    if status not in {"bot_gate", "rate_limited"}:
        return ""
    hours = random.uniform(float(min_hours), float(max_hours))
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def active_cooldown(config: KeywordConfig) -> tuple[bool, str]:
    if not config.cooldown_path.exists():
        return False, ""
    try:
        data = json.loads(config.cooldown_path.read_text(encoding="utf-8"))
    except Exception:
        return False, ""
    until = parse_iso(data.get("cooldown_until"))
    if until and until > datetime.now(timezone.utc):
        return True, until.isoformat()
    return False, ""


def save_cooldown(config: KeywordConfig, status: str, until: str, error_excerpt: str) -> None:
    if not until:
        return
    config.ensure_dirs()
    config.cooldown_path.write_text(
        json.dumps({"status": status, "cooldown_until": until, "error_excerpt": error_excerpt[:500], "created_at": now_iso()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def existing_attempt_counts(attempts: pd.DataFrame) -> dict[str, int]:
    if attempts.empty or "video_id" not in attempts.columns:
        return {}
    return attempts.groupby("video_id", dropna=False).size().astype(int).to_dict()


def already_downloaded_ok(attempts: pd.DataFrame) -> set[str]:
    if attempts.empty or "download_status" not in attempts.columns:
        return set()
    return set(attempts.loc[attempts["download_status"].fillna("").astype(str).eq("ok"), "video_id"].fillna("").astype(str).tolist())


def blocked_until_map(attempts: pd.DataFrame) -> dict[str, datetime]:
    out: dict[str, datetime] = {}
    if attempts.empty or "next_allowed_at" not in attempts.columns:
        return out
    for row in attempts.itertuples(index=False):
        video_id = clean_text(getattr(row, "video_id", ""))
        next_allowed = parse_iso(getattr(row, "next_allowed_at", ""))
        if video_id and next_allowed:
            current = out.get(video_id)
            if current is None or next_allowed > current:
                out[video_id] = next_allowed
    return out


def hangul_count(text: object) -> int:
    return sum(1 for ch in clean_text(text) if "\uac00" <= ch <= "\ud7a3")


def org_filter_hit(row: dict[str, object]) -> str:
    text = " ".join(clean_text(row.get(key)) for key in ["title", "uploader", "channel_id", "channel_handle", "channel_url", "description_excerpt"])
    hits = contains_any(text, OFFICIAL_BLOCKLIST)
    if hits:
        return "blocklist:" + ",".join(hits[:5])
    if re.search(r"\b(news|knn)\b", text.casefold()):
        return "organization_like_news"
    return ""


def keyword_specific_exclude(row: dict[str, object]) -> str:
    slug = clean_text(row.get("keyword_slug") or row.get("slug"))
    text = " ".join(clean_text(row.get(key)) for key in ["title", "search_query", "description_excerpt"]).casefold()
    if slug == "crosswalk_road":
        hits = [
            token
            for token in [
                "diablo",
                "디아블로",
                "라키스",
                "성채",
                "교각",
                "쌍수야만",
                "분화구",
                "던전",
                "악마사냥꾼",
                "대륙횡단",
                "미국 자동차로 횡단",
                "국경을 횡단",
                "횡단열차",
            ]
            if token in text
        ]
        if hits:
            return "crosswalk_game_location:" + ",".join(hits[:3])
    return ""


def query_feedback_stats(row: pd.Series, feedback: pd.DataFrame | None) -> dict[str, float | int | str]:
    if feedback is None or feedback.empty:
        return {
            "matched_by": "",
            "downloaded": 0,
            "asr_hits": 0,
            "accepted": 0,
            "asr_nohit": 0,
            "accepted_per_download": 0.0,
            "asr_hit_per_download": 0.0,
        }
    frame = feedback.copy()
    for col in ["search_query", "query_family"]:
        if col not in frame.columns:
            frame[col] = ""
    query = clean_text(row.get("search_query"))
    family = clean_text(row.get("query_family"))
    matches = [
        ("query_family", frame[(frame["search_query"].fillna("").astype(str) == query) & (frame["query_family"].fillna("").astype(str) == family)]),
        ("query", frame[frame["search_query"].fillna("").astype(str) == query]),
        ("family", frame[frame["query_family"].fillna("").astype(str) == family]),
    ]
    subset = pd.DataFrame()
    matched_by = ""
    for label, candidate in matches:
        if not candidate.empty:
            subset = candidate
            matched_by = label
            break
    if subset.empty:
        return {
            "matched_by": "",
            "downloaded": 0,
            "asr_hits": 0,
            "accepted": 0,
            "asr_nohit": 0,
            "accepted_per_download": 0.0,
            "asr_hit_per_download": 0.0,
        }
    stats: dict[str, float | int | str] = {"matched_by": matched_by}
    for col in ["downloaded", "asr_hits", "accepted", "asr_nohit"]:
        if col in subset.columns:
            series = pd.to_numeric(subset[col], errors="coerce").fillna(0)
            stats[col] = int(series.sum())
        else:
            stats[col] = 0
    downloaded = int(stats["downloaded"])
    stats["accepted_per_download"] = round(float(stats["accepted"]) / downloaded, 6) if downloaded else 0.0
    stats["asr_hit_per_download"] = round(float(stats["asr_hits"]) / downloaded, 6) if downloaded else 0.0
    return stats


def target_likelihood_for_row(row: pd.Series, feedback: pd.DataFrame | None = None) -> dict[str, object]:
    evidence_type, evidence_fields = row_keyword_evidence(row)
    prior = query_feedback_stats(row, feedback)
    family = clean_text(row.get("query_family"))
    slug = clean_text(row.get("keyword_slug") or row.get("slug"))
    risk = keyword_specific_exclude(row.to_dict())
    score = 0.0
    reasons: list[str] = []

    evidence_scores = {
        "subtitle_keyword": 115.0,
        "description_keyword": 65.0,
        "title_keyword": 50.0,
        "metadata_keyword": 45.0,
        "none": -20.0,
    }
    score += evidence_scores.get(evidence_type, -20.0)
    reasons.append(f"evidence={evidence_type}")
    if evidence_fields:
        reasons.append("fields=" + ",".join(evidence_fields))

    accepted_rate = float(prior["accepted_per_download"])
    hit_rate = float(prior["asr_hit_per_download"])
    downloaded = int(prior["downloaded"])
    accepted = int(prior["accepted"])
    asr_hits = int(prior["asr_hits"])
    asr_nohit = int(prior["asr_nohit"])
    if accepted_rate > 0:
        score += min(85.0, 45.0 + accepted_rate * 15.0)
        if accepted >= 3:
            score += 10.0
    elif hit_rate > 0:
        score += min(25.0, 10.0 + hit_rate * 15.0)
    elif downloaded >= 3:
        score -= 35.0
    if downloaded >= 10 and asr_hits == 0:
        score -= 25.0

    if family == "title_hidden_rescue":
        score -= 35.0
        if evidence_type == "none" and asr_hits == 0:
            score -= 35.0
    elif family in {"semantic_context", "speech_template"}:
        score += 5.0
    elif family in {"literal", "particle", "manual"} and evidence_type != "none":
        score += 5.0

    if slug in {"hospitalization_fee", "crosswalk_road", "phonology", "uproar"}:
        if evidence_type == "none" and asr_hits == 0:
            score -= 45.0
        if family == "title_hidden_rescue" and accepted == 0:
            score -= 40.0
        if slug == "hospitalization_fee" and evidence_type == "none" and accepted > 0:
            score += 15.0
            reasons.append("hard_keyword_feedback_probe")
        if slug == "crosswalk_road" and evidence_type == "none" and family == "literal" and accepted > 0:
            score += 55.0
            reasons.append("crosswalk_literal_feedback_probe")
        if (
            slug == "crosswalk_road"
            and evidence_type == "none"
            and family == "channel_caption_probe"
            and accepted >= 5
            and accepted_rate >= 0.5
        ):
            score += 75.0
            reasons.append("verified_channel_feedback_probe")
        if (
            slug == "crosswalk_road"
            and evidence_type == "none"
            and family == "semantic_context"
            and accepted >= 5
            and accepted_rate >= 0.4
        ):
            channel_text = " ".join(clean_text(row.get(key)) for key in ["title", "uploader", "channel"]).casefold()
            if "lyun" in channel_text or "운전포인트" in channel_text or "car driving point" in channel_text:
                score += 90.0
                reasons.append("verified_lyun_channel_probe")
    if slug == "crosswalk_road" and evidence_type not in {"subtitle_keyword", "description_keyword", "title_keyword", "metadata_keyword"}:
        score -= 40.0
    if risk:
        score = -100.0
        reasons.append(f"risk={risk}")

    if score >= 75:
        tier = "priority_audio_probe"
    elif score >= 38:
        tier = "normal"
    elif score >= 20:
        tier = "audit_only"
    else:
        tier = "skip_low_likelihood"

    query_yield = (
        f"matched_by={prior['matched_by']};downloaded={downloaded};"
        f"asr_hits={asr_hits};accepted={accepted};asr_nohit={asr_nohit};"
        f"accepted_per_download={accepted_rate:.6f};asr_hit_per_download={hit_rate:.6f}"
    )
    reasons.append(query_yield)
    if family:
        reasons.append(f"family={family}")
    return {
        "target_likelihood_score": round(score, 3),
        "target_likelihood_reason": ";".join(reasons),
        "pre_download_evidence_type": evidence_type,
        "query_yield_prior": query_yield,
        "query_prior_downloaded": downloaded,
        "query_prior_asr_hits": asr_hits,
        "query_prior_accepted": accepted,
        "query_prior_nohit": asr_nohit,
        "download_decision_tier": tier,
    }


def annotate_target_likelihood(targets: pd.DataFrame, feedback: pd.DataFrame | None = None) -> pd.DataFrame:
    if targets.empty:
        return targets.copy()
    out = targets.copy()
    annotations = out.apply(lambda row: target_likelihood_for_row(row, feedback), axis=1)
    ann = pd.DataFrame(annotations.tolist(), index=out.index)
    for col in ann.columns:
        out[col] = ann[col]
    return out


def candidate_priority_score(row: pd.Series) -> float:
    title = clean_text(row.get("title"))
    query = clean_text(row.get("search_query"))
    uploader = clean_text(row.get("uploader"))
    text = f"{title} {query} {uploader}".casefold()
    score = min(hangul_count(title), 30) * 1.5
    for token, weight in [("브이로그", 22), ("vlog", 18), ("여행", 14), ("일상", 14), ("먹방", 12), ("맛집", 10), ("리뷰", 8), ("카페", 6)]:
        if token in text:
            score += weight
    for token, penalty in [("drone", 30), ("드론", 30), ("4k", 15), ("news", 40), ("뉴스", 40), ("공연", 30), ("노래", 30), ("music", 30), ("official", 40)]:
        if token in text:
            score -= penalty
    slug = clean_text(row.get("keyword_slug") or row.get("slug"))
    keyword_specific_penalties = {
        "crosswalk_road": [
            ("diablo", 250),
            ("디아블로", 250),
            ("라키스", 250),
            ("성채", 220),
            ("교각", 220),
            ("쌍수야만", 220),
            ("분화구", 180),
            ("던전", 180),
            ("악마사냥꾼", 180),
            ("게임", 120),
        ],
        "phonology": [
            ("수능", 35),
            ("고3", 30),
            ("전국연합", 30),
            ("문제풀이", 25),
        ],
    }
    for token, penalty in keyword_specific_penalties.get(slug, []):
        if token in text:
            score -= penalty
    duration = finite_float(row.get("duration"))
    if duration:
        if 180 <= duration <= 1500:
            score += 15
        elif duration < 120:
            score -= 15
        elif duration > 1700:
            score -= 10
    query_rank = finite_float(row.get("query_rank_score"))
    if query_rank is not None:
        score += min(max(query_rank, 0.0), 140.0) * 0.18
    budget_weight = finite_float(row.get("budget_weight"))
    if budget_weight is not None:
        score += min(max(budget_weight, 0.0), 5.0) * 4.0
    likelihood = finite_float(row.get("target_likelihood_score"))
    if likelihood is not None:
        score += likelihood * 0.9
    family = clean_text(row.get("query_family"))
    if family == "title_hidden_rescue":
        score -= 6
    elif family == "semantic_context":
        score += 5
    elif family == "speech_template":
        score += 3
    return score


def quarantined_video_ids(attempts: pd.DataFrame, max_failures: int = 2) -> set[str]:
    if attempts.empty or "download_status" not in attempts.columns or "video_id" not in attempts.columns:
        return set()
    statuses = {"unavailable", "unknown_error", "too_long", "ffmpeg_failed"}
    failed = attempts[attempts["download_status"].fillna("").astype(str).isin(statuses)]
    if failed.empty:
        return set()
    counts = failed.groupby("video_id", dropna=False).size()
    return set(counts[counts >= max_failures].index.astype(str).tolist())


def select_download_targets(
    videos: pd.DataFrame,
    attempts: pd.DataFrame,
    limit: int,
    ignore_blocked: bool = False,
    selection_mode: str = "priority",
    random_seed: int | None = None,
    allowed_official_statuses: set[str] | None = None,
    allow_org_filter: bool = False,
    query_feedback: pd.DataFrame | None = None,
    include_low_likelihood: bool = False,
    include_audit_candidates: bool = False,
) -> pd.DataFrame:
    targets = videos.copy()
    if "candidate_status" in targets.columns:
        targets = targets[targets["candidate_status"].fillna("").astype(str).eq("candidate")].copy()
    if "official_filter_status" in targets.columns:
        allowed = allowed_official_statuses or {"pass"}
        targets = targets[targets["official_filter_status"].fillna("").astype(str).isin(allowed)].copy()
    if "video_id" in targets.columns:
        targets = targets[targets["video_id"].fillna("").astype(str).ne("")].copy()
    if not targets.empty and not allow_org_filter:
        org_mask = targets.apply(lambda row: bool(org_filter_hit(row.to_dict())), axis=1)
        targets = targets[~org_mask].copy()
    if not targets.empty and "keyword" in targets.columns:
        computed_keyword_in_metadata = targets.apply(row_keyword_in_metadata, axis=1)
        if "keyword_in_metadata" not in targets.columns:
            targets["keyword_in_metadata"] = computed_keyword_in_metadata
        else:
            existing_keyword = targets["keyword_in_metadata"].fillna("").astype(str).str.casefold()
            missing_keyword = existing_keyword.eq("")
            targets.loc[missing_keyword, "keyword_in_metadata"] = computed_keyword_in_metadata[missing_keyword]
    if not targets.empty:
        targets = annotate_target_likelihood(targets, query_feedback)
    if not targets.empty:
        if "requires_keyword_in_title" in targets.columns:
            requires_text = targets["requires_keyword_in_title"].fillna("").astype(str).str.casefold()
            requires = requires_text.isin({"true", "1", "yes"})
            blank_requires = requires_text.eq("")
            if "query_family" in targets.columns:
                rescue_family = targets["query_family"].fillna("").astype(str).eq("title_hidden_rescue")
                requires = requires | (blank_requires & ~rescue_family)
            else:
                requires = requires | blank_requires
        else:
            requires = pd.Series(True, index=targets.index)
        if "keyword_in_metadata" in targets.columns:
            has_keyword = targets["keyword_in_metadata"].fillna("").astype(str).str.casefold().isin({"true", "1", "yes"})
        else:
            has_keyword = pd.Series(True, index=targets.index)
        prior_hits = pd.to_numeric(targets.get("query_prior_asr_hits", pd.Series(0, index=targets.index)), errors="coerce").fillna(0).gt(0)
        prior_accepted = pd.to_numeric(targets.get("query_prior_accepted", pd.Series(0, index=targets.index)), errors="coerce").fillna(0).gt(0)
        transcript_has_keyword = (
            targets.get("transcript_keyword_status", pd.Series("", index=targets.index))
            .fillna("")
            .astype(str)
            .isin({"keyword_exact", "keyword_variant"})
        )
        targets = targets[(~requires) | has_keyword | prior_hits | prior_accepted | transcript_has_keyword].copy()
    ok = already_downloaded_ok(attempts)
    if ok:
        targets = targets[~targets["video_id"].fillna("").astype(str).isin(ok)].copy()
    if not ignore_blocked:
        blocked = blocked_until_map(attempts)
        if blocked:
            now = datetime.now(timezone.utc)
            targets = targets[~targets["video_id"].fillna("").astype(str).map(lambda video_id: blocked.get(video_id, now - timedelta(seconds=1)) > now)].copy()
    quarantined = quarantined_video_ids(attempts)
    if quarantined and "video_id" in targets.columns:
        targets = targets[~targets["video_id"].fillna("").astype(str).isin(quarantined)].copy()
    if not targets.empty and "target_likelihood_score" not in targets.columns:
        targets = annotate_target_likelihood(targets, query_feedback)
    if not targets.empty:
        if not include_low_likelihood:
            targets = targets[~targets["download_decision_tier"].fillna("").astype(str).eq("skip_low_likelihood")].copy()
        if not include_audit_candidates:
            targets = targets[~targets["download_decision_tier"].fillna("").astype(str).eq("audit_only")].copy()
    if not targets.empty:
        targets["_priority"] = targets.apply(candidate_priority_score, axis=1)
        sort_cols = [col for col in ["_priority", "search_rank", "duration"] if col in targets.columns]
        ascending = [False if col == "_priority" else True for col in sort_cols]
        targets = targets.sort_values(sort_cols, ascending=ascending, na_position="last")
    if limit:
        if selection_mode == "random":
            targets = targets.sample(n=min(limit, len(targets)), random_state=random_seed).copy()
        elif selection_mode in {"mixed", "adaptive_mixed"} and len(targets) > limit > 1:
            if selection_mode == "adaptive_mixed" and "query_family" in targets.columns:
                family = targets["query_family"].fillna("").astype(str)
                rescue_pool = targets[family.eq("title_hidden_rescue")].copy()
                strict_pool = targets[~family.eq("title_hidden_rescue")].copy()
                if not strict_pool.empty:
                    priority_n = min(len(strict_pool), max(1, math.ceil(limit * 0.7)))
                    priority = strict_pool.head(priority_n).copy()
                    rest = targets.drop(priority.index)
                    if limit < 10:
                        rescue_n = 0
                    else:
                        rescue_n = max(0, min(limit - len(priority), math.ceil(limit * 0.1)))
                    rescue = rescue_pool.drop(priority.index, errors="ignore").head(rescue_n).copy()
                    rest = rest.drop(rescue.index, errors="ignore")
                    random_n = min(limit - len(priority) - len(rescue), len(rest))
                    random_part = rest.sample(n=random_n, random_state=random_seed).copy() if random_n else rest.head(0).copy()
                    targets = pd.concat([priority, rescue, random_part], ignore_index=True, sort=False)
                else:
                    targets = rescue_pool.head(limit).copy()
            else:
                priority_n = max(1, limit // 2)
                priority = targets.head(priority_n).copy()
                rest = targets.drop(priority.index)
                random_n = min(limit - len(priority), len(rest))
                random_part = rest.sample(n=random_n, random_state=random_seed).copy() if random_n else rest.head(0).copy()
                targets = pd.concat([priority, random_part], ignore_index=True, sort=False)
        else:
            targets = targets.head(limit).copy()
    return targets.drop(columns=["_priority"], errors="ignore").reset_index(drop=True)


def download_audio_to_wav(url: str, out_wav: Path, ffmpeg: str) -> Path:
    yt_dlp = require_yt_dlp()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_template = str(out_wav.with_suffix(".%(ext)s"))
    opts = {"quiet": True, "no_warnings": True, "format": "bestaudio/best", "outtmpl": tmp_template, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    candidates = [p for p in out_wav.parent.glob(out_wav.stem + ".*") if p.suffix.lower() != ".wav"]
    if not candidates and out_wav.exists():
        return out_wav
    if not candidates:
        raise FileNotFoundError(f"yt-dlp did not create a downloadable audio file for {out_wav}")
    source = candidates[0]
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vn", "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(command, check=True)
    for candidate in candidates:
        if candidate.exists() and candidate.resolve() != out_wav.resolve():
            candidate.unlink()
    if not out_wav.exists():
        raise FileNotFoundError(f"ffmpeg did not create {out_wav}")
    return out_wav


def audio_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
    except Exception:
        try:
            with wave.open(str(path), "rb") as handle:
                return float(handle.getnframes()) / float(handle.getframerate())
        except Exception:
            return 0.0


def download_queue(
    config: KeywordConfig,
    limit: int,
    sleep_min: float,
    sleep_max: float,
    cooldown_hours_min: float,
    cooldown_hours_max: float,
    ignore_cooldown: bool,
    run_id: str,
    selection_mode: str = "priority",
) -> pd.DataFrame:
    config.ensure_dirs()
    cooling, until_text = active_cooldown(config)
    if cooling and not ignore_cooldown:
        print(f"download cooldown active until {until_text}; no downloads attempted")
        return read_optional(config.attempts_path)
    videos = read_table(config.videos_path)
    attempts = read_optional(config.attempts_path)
    attempt_counts = existing_attempt_counts(attempts)
    seed = int(hashlib.md5(run_id.encode("utf-8")).hexdigest()[:8], 16) if run_id else None
    query_feedback = summarize_query_feedback(config)
    targets = select_download_targets(
        videos,
        attempts,
        limit,
        selection_mode=selection_mode,
        random_seed=seed,
        allowed_official_statuses=download_allowed_official_statuses(config),
        allow_org_filter=allow_org_filter_download(config),
        query_feedback=query_feedback,
    )
    if targets.empty:
        print("no download targets after target-likelihood filtering")
        summarize_query_feedback(config)
        return normalize_attempts_frame(attempts, config) if not attempts.empty else attempts
    ffmpeg = ffmpeg_path()
    new_rows: list[dict[str, object]] = []
    for idx, row in enumerate(targets.itertuples(index=False), 1):
        video_id = clean_text(getattr(row, "video_id", ""))
        url = clean_text(getattr(row, "url", "") or getattr(row, "webpage_url", "") or video_url(video_id))
        attempt_no = int(attempt_counts.get(video_id, 0)) + 1
        attempt_counts[video_id] = attempt_no
        attempt_id = f"{video_id}:{attempt_no}:{hashlib.md5((url + str(attempt_no)).encode('utf-8')).hexdigest()[:8]}"
        audio_path = config.tmp_dir / "full_audio" / f"{slugify_keyword(video_id)}.wav"
        status = "unknown_error"
        error_excerpt = ""
        duration = ""
        next_allowed = ""
        try:
            duration_value = finite_float(getattr(row, "duration", ""))
            if duration_value and duration_value > MAX_VIDEO_DURATION_SEC:
                raise RuntimeError("duration_gt_30min")
            downloaded = audio_path if audio_path.exists() else download_audio_to_wav(url, audio_path, ffmpeg)
            duration = round(audio_duration(downloaded), 6)
            status = "ok"
        except Exception as exc:
            error_excerpt = f"{type(exc).__name__}: {str(exc)}"[:1000]
            status = classify_download_error(error_excerpt)
            next_allowed = cooldown_until(status, cooldown_hours_min, cooldown_hours_max)
        record = {
            "download_attempt_id": attempt_id,
            "video_id": video_id,
            "url": url,
            "title": clean_text(getattr(row, "title", "")),
            "uploader": clean_text(getattr(row, "uploader", "")),
            "channel_id": clean_text(getattr(row, "channel_id", "")),
            "search_query": clean_text(getattr(row, "search_query", "")),
            "query_family": clean_text(getattr(row, "query_family", "")),
            "query_generator": clean_text(getattr(row, "query_generator", "")),
            "query_rank_score": clean_text(getattr(row, "query_rank_score", "")),
            "budget_weight": clean_text(getattr(row, "budget_weight", "")),
            "requires_keyword_in_title": clean_text(getattr(row, "requires_keyword_in_title", "")),
            "keyword_in_metadata": clean_text(getattr(row, "keyword_in_metadata", "")),
            "semantic_context": clean_text(getattr(row, "semantic_context", "")),
            "policy_profile": config.policy_profile,
            "official_policy": config.official_policy,
            "natural_speech_policy": config.natural_speech_policy,
            "discovery_source": clean_text(getattr(row, "discovery_source", "")),
            "metadata_quality": clean_text(getattr(row, "metadata_quality", "")),
            "target_likelihood_score": clean_text(getattr(row, "target_likelihood_score", "")),
            "target_likelihood_reason": clean_text(getattr(row, "target_likelihood_reason", "")),
            "pre_download_evidence_type": clean_text(getattr(row, "pre_download_evidence_type", "")),
            "query_yield_prior": clean_text(getattr(row, "query_yield_prior", "")),
            "download_decision_tier": clean_text(getattr(row, "download_decision_tier", "")),
            "download_status": status,
            "error_excerpt": error_excerpt,
            "attempt_count": attempt_no,
            "last_attempt_at": now_iso(),
            "retry_after": next_allowed,
            "next_allowed_at": next_allowed,
            "audio_path": str(audio_path.resolve()) if status == "ok" and audio_path.exists() else "",
            "audio_duration_sec": duration,
            "collection_run_id": run_id,
        }
        new_rows.append(record)
        attempts_out = pd.concat([attempts, pd.DataFrame.from_records(new_rows)], ignore_index=True, sort=False).drop_duplicates("download_attempt_id", keep="first")
        write_frame(normalize_attempts_frame(attempts_out, config), config.attempts_path)
        print(f"download {idx:,}/{len(targets):,} video={video_id} status={status} attempt={attempt_no}")
        if status in {"bot_gate", "rate_limited"}:
            save_cooldown(config, status, next_allowed, error_excerpt)
            print(f"stopping downloads after {status}; cooldown_until={next_allowed}")
            break
        if idx < len(targets):
            sleep_sec = random.uniform(float(sleep_min), float(sleep_max))
            if sleep_sec > 0:
                time.sleep(sleep_sec)
    out = pd.concat([attempts, pd.DataFrame.from_records(new_rows)], ignore_index=True, sort=False).drop_duplicates("download_attempt_id", keep="first")
    out = normalize_attempts_frame(out, config)
    write_frame(out, config.attempts_path)
    if len(out):
        print(out["download_status"].value_counts(dropna=False).to_string())
    summarize_query_feedback(config)
    return out


def transcript_hydration_targets(config: KeywordConfig, limit: int) -> pd.DataFrame:
    videos = read_table(config.videos_path)
    feedback = read_optional(config.query_feedback_path)
    targets = videos.copy()
    if "candidate_status" in targets.columns:
        targets = targets[targets["candidate_status"].fillna("").astype(str).eq("candidate")].copy()
    if "official_filter_status" in targets.columns:
        targets = targets[targets["official_filter_status"].fillna("").astype(str).isin(download_allowed_official_statuses(config))].copy()
    if not targets.empty and not allow_org_filter_download(config):
        org_mask = targets.apply(lambda row: bool(org_filter_hit(row.to_dict())), axis=1)
        targets = targets[~org_mask].copy()
    if targets.empty:
        return targets
    targets = annotate_target_likelihood(targets, feedback)
    has_keyword = targets.apply(row_keyword_in_metadata, axis=1)
    query_text = targets.get("search_query", pd.Series("", index=targets.index)).fillna("").astype(str).map(norm_hangul)
    query_has_keyword = pd.Series(False, index=targets.index)
    for value in [config.keyword, *config.variants]:
        normalized = norm_hangul(value)
        if normalized:
            query_has_keyword = query_has_keyword | query_text.str.contains(normalized, regex=False)
    family = targets["query_family"].fillna("").astype(str) if "query_family" in targets.columns else pd.Series("", index=targets.index)
    prior_hits = pd.to_numeric(targets.get("query_prior_asr_hits", pd.Series(0, index=targets.index)), errors="coerce").fillna(0).gt(0)
    prior_accepted = pd.to_numeric(targets.get("query_prior_accepted", pd.Series(0, index=targets.index)), errors="coerce").fillna(0).gt(0)
    targets = targets[has_keyword | query_has_keyword | prior_hits | prior_accepted | family.eq("channel_caption_probe")].copy()
    if targets.empty:
        return targets
    hydrated = targets["transcript_hydration_status"].fillna("").astype(str) if "transcript_hydration_status" in targets.columns else pd.Series("", index=targets.index)
    keyword_status_text = targets["transcript_keyword_status"].fillna("").astype(str) if "transcript_keyword_status" in targets.columns else pd.Series("", index=targets.index)
    cue_start = targets["transcript_keyword_start"].fillna("").astype(str) if "transcript_keyword_start" in targets.columns else pd.Series("", index=targets.index)
    needs_cue_refresh = hydrated.eq("ok") & keyword_status_text.isin({"keyword_exact", "keyword_variant"}) & cue_start.eq("")
    retryable_caption_error = hydrated.str.contains("caption_error:HTTPError:HTTP Error 429", regex=False)
    targets = targets[hydrated.eq("") | needs_cue_refresh | retryable_caption_error].copy()
    if targets.empty:
        return targets
    has_keyword = targets.apply(row_keyword_in_metadata, axis=1)
    query_text = targets.get("search_query", pd.Series("", index=targets.index)).fillna("").astype(str).map(norm_hangul)
    query_has_keyword = pd.Series(False, index=targets.index)
    for value in [config.keyword, *config.variants]:
        normalized = norm_hangul(value)
        if normalized:
            query_has_keyword = query_has_keyword | query_text.str.contains(normalized, regex=False)
    family = targets["query_family"].fillna("").astype(str) if "query_family" in targets.columns else pd.Series("", index=targets.index)
    tier = targets["download_decision_tier"].fillna("").astype(str) if "download_decision_tier" in targets.columns else pd.Series("", index=targets.index)
    score = pd.to_numeric(targets["target_likelihood_score"], errors="coerce").fillna(-999) if "target_likelihood_score" in targets.columns else pd.Series(0, index=targets.index)
    targets["_hydrate_priority"] = 0
    targets.loc[has_keyword, "_hydrate_priority"] += 1000
    targets.loc[query_has_keyword, "_hydrate_priority"] += 700
    targets.loc[tier.eq("priority_audio_probe"), "_hydrate_priority"] += 500
    targets.loc[tier.eq("normal"), "_hydrate_priority"] += 250
    targets.loc[family.ne("title_hidden_rescue"), "_hydrate_priority"] += 100
    targets["_hydrate_priority"] += score
    targets = targets.sort_values(["_hydrate_priority", "search_rank", "duration"], ascending=[False, True, True], na_position="last")
    if limit:
        targets = targets.head(limit).copy()
    return targets.drop(columns=["_hydrate_priority"], errors="ignore").reset_index(drop=True)


def hydrate_transcripts(config: KeywordConfig, limit: int, timeout: int = 20) -> pd.DataFrame:
    config.ensure_dirs()
    videos = read_table(config.videos_path)
    if videos.empty:
        return videos
    targets = transcript_hydration_targets(config, limit)
    if targets.empty:
        print("no transcript hydration targets")
        return videos
    updates: dict[str, dict[str, object]] = {}
    for idx, row in enumerate(targets.itertuples(index=False), 1):
        row_data = row._asdict()
        video_id = clean_text(row_data.get("video_id"))
        patch = transcript_hydration_patch(row_data, config, timeout=timeout)
        updates[video_id] = patch
        status = clean_text(patch.get("transcript_hydration_status"))
        keyword_status_text = clean_text(patch.get("transcript_keyword_status"))
        print(f"transcript {idx}/{len(targets)} video={video_id} status={status} keyword={keyword_status_text}")
    out = videos.copy()
    for video_id, patch in updates.items():
        mask = out["video_id"].fillna("").astype(str).eq(video_id)
        for key, value in patch.items():
            if key not in out.columns:
                out[key] = ""
            out.loc[mask, key] = value
    out = normalize_video_frame(out, config)
    write_frame(out, config.videos_path)
    summarize_query_feedback(config)
    return out


def metadata_hydration_targets(config: KeywordConfig, limit: int) -> pd.DataFrame:
    videos = read_table(config.videos_path)
    if videos.empty:
        return videos
    targets = videos.copy()
    if "metadata_hydration_status" in targets.columns:
        hydrated = targets["metadata_hydration_status"].fillna("").astype(str).eq("ok")
        targets = targets[~hydrated].copy()
    if "regular_video_reason" in targets.columns:
        targets = targets[targets["regular_video_reason"].fillna("").astype(str).isin({"missing_duration", ""})].copy()
    query_text = targets.get("search_query", pd.Series("", index=targets.index)).fillna("").astype(str).map(norm_hangul)
    query_has_keyword = pd.Series(False, index=targets.index)
    for value in [config.keyword, *config.variants]:
        normalized = norm_hangul(value)
        if normalized:
            query_has_keyword = query_has_keyword | query_text.str.contains(normalized, regex=False)
    if "keyword_in_metadata" in targets.columns:
        has_keyword = targets["keyword_in_metadata"].fillna("").astype(str).str.casefold().isin({"true", "1", "yes"})
        targets = targets[has_keyword | query_has_keyword].copy()
    else:
        targets = targets[query_has_keyword].copy()
    if targets.empty:
        return targets
    rank = pd.to_numeric(targets.get("query_rank_score", pd.Series(0, index=targets.index)), errors="coerce").fillna(0)
    targets = targets.assign(_metadata_priority=rank)
    sort_cols = [col for col in ["_metadata_priority", "search_rank"] if col in targets.columns]
    ascending = [False if col == "_metadata_priority" else True for col in sort_cols]
    if sort_cols:
        targets = targets.sort_values(sort_cols, ascending=ascending, na_position="last")
    if limit:
        targets = targets.head(limit).copy()
    return targets.drop(columns=["_metadata_priority"], errors="ignore").reset_index(drop=True)


def hydrate_metadata_rows(config: KeywordConfig, limit: int, sleep_sec: float = 0.0) -> pd.DataFrame:
    config.ensure_dirs()
    videos = read_table(config.videos_path)
    if videos.empty:
        return videos
    targets = metadata_hydration_targets(config, limit)
    if targets.empty:
        print("no metadata hydration targets")
        return videos
    updates: dict[str, dict[str, object]] = {}
    for idx, row in enumerate(targets.itertuples(index=False), 1):
        row_data = row._asdict()
        video_id = clean_text(row_data.get("video_id"))
        patch = hydrated_metadata_patch(row_data)
        if clean_text(patch.get("metadata_hydration_status")) == "ok":
            regular, regular_reason = is_regular_video({**row_data, **patch})
            official_status = clean_text(patch.get("official_filter_status") or row_data.get("official_filter_status"))
            patch["is_regular_video"] = "true" if regular else "false"
            patch["regular_video_reason"] = regular_reason
            patch["candidate_status"] = candidate_status_for(regular, official_status, config)
            patch["keyword_in_metadata"] = "true" if keyword_in_metadata({**row_data, **patch}, config) else "false"
            patch.update(config_policy_columns(config))
        updates[video_id] = patch
        status = clean_text(patch.get("metadata_hydration_status"))
        regular_reason = clean_text(patch.get("regular_video_reason"))
        candidate_status = clean_text(patch.get("candidate_status"))
        print(f"metadata {idx}/{len(targets)} video={video_id} status={status} regular={regular_reason} candidate={candidate_status}")
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    out = videos.copy()
    for video_id, patch in updates.items():
        mask = out["video_id"].fillna("").astype(str).eq(video_id)
        for key, value in patch.items():
            if key not in out.columns:
                out[key] = ""
            out.loc[mask, key] = value
    out = normalize_video_frame(out, config)
    write_frame(out, config.videos_path)
    summarize_query_feedback(config)
    return out


def load_model(name: str):
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError("faster-whisper is required") from exc
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(name, device=device, compute_type=compute_type)


def tool_versions(asr_model: str) -> str:
    versions: dict[str, object] = {"asr_model": asr_model}
    try:
        import faster_whisper

        versions["faster_whisper"] = getattr(faster_whisper, "__version__", "")
    except Exception:
        pass
    try:
        import yt_dlp

        versions["yt_dlp"] = getattr(yt_dlp, "__version__", "")
    except Exception:
        pass
    try:
        import imageio_ffmpeg

        versions["ffmpeg"] = imageio_ffmpeg.get_ffmpeg_version()
    except Exception:
        pass
    return json_dumps(versions)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), always_2d=False)
    y = np.asarray(y)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32, copy=False)
    if sr != SAMPLE_RATE and y.size:
        y = librosa.resample(y, orig_sr=int(sr), target_sr=SAMPLE_RATE).astype(np.float32)
        sr = SAMPLE_RATE
    return y, int(sr)


def write_audio_window(source: Path, out_path: Path, start: float, end: float) -> bool:
    y, sr = read_wav(source)
    if y.size == 0:
        return False
    duration = len(y) / sr
    start = max(0.0, min(float(start), duration))
    end = max(start, min(float(end), duration))
    if end - start < 0.08:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y[int(round(start * sr)) : int(round(end * sr))], sr)
    return True


def write_spectrogram(source: Path, out_path: Path, start: float, end: float, spans: list[tuple[float, float, str, str]]) -> bool:
    y, sr = read_wav(source)
    if y.size == 0:
        return False
    duration = len(y) / sr
    start = max(0.0, min(float(start), duration))
    end = max(start, min(float(end), duration))
    if end - start < 0.08:
        return False
    clip = y[int(round(start * sr)) : int(round(end * sr))]
    if clip.size == 0:
        return False
    freqs, _times, spec = signal.spectrogram(clip, fs=sr, window="hann", nperseg=400, noverlap=240, nfft=512, scaling="spectrum", mode="magnitude")
    spec = np.maximum(spec, 1e-10)
    db = 20.0 * np.log10(spec / np.max(spec))
    max_freq = min(8000, sr / 2)
    keep = freqs <= max_freq
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.imshow(db[keep, :], origin="lower", aspect="auto", cmap="gray_r", extent=[start, end, 0, max_freq], vmin=-80, vmax=0)
    for span_start, span_end, label, color in spans:
        ax.axvspan(span_start, span_end, color=color, alpha=0.25)
        ax.axvline(span_start, color=color, lw=1)
        ax.axvline(span_end, color=color, lw=1)
        ax.text(span_start, max_freq * 0.95, label, color=color, fontsize=8)
    ax.set_xlim(start, end)
    ax.set_xlabel("sec")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def transcribe_keyword_hits(model, path: Path, config: KeywordConfig) -> tuple[list[dict[str, object]], str]:
    segments, _info = model.transcribe(str(path), language="ko", vad_filter=True, beam_size=5, word_timestamps=True)
    hits: list[dict[str, object]] = []
    text_parts: list[str] = []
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
                        "transcript_source": "asr_word",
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
                        "transcript_source": "asr_segment",
                    }
                )
    return dedupe_hits(hits), " ".join(text_parts)


def hit_rank(hit: dict[str, object]) -> tuple[int, float]:
    status_rank = {"keyword_exact": 2, "keyword_variant": 1}.get(clean_text(hit.get("asr_keyword_status")), 0)
    start = finite_float(hit.get("asr_keyword_start")) or 0.0
    end = finite_float(hit.get("asr_keyword_end")) or start
    return status_rank, -(end - start)


def dedupe_hits(hits: list[dict[str, object]]) -> list[dict[str, object]]:
    if not hits:
        return []
    ordered = sorted(hits, key=lambda item: (finite_float(item.get("asr_keyword_start")) or 0.0, finite_float(item.get("asr_keyword_end")) or 0.0))
    groups: list[list[dict[str, object]]] = []
    for hit in ordered:
        start = finite_float(hit.get("asr_keyword_start")) or 0.0
        if not groups:
            groups.append([hit])
            continue
        last_start = finite_float(groups[-1][-1].get("asr_keyword_start")) or 0.0
        if abs(start - last_start) <= 1.0:
            groups[-1].append(hit)
        else:
            groups.append([hit])
    return [max(group, key=hit_rank) for group in groups]


def vad_speech_ratio(y: np.ndarray, sr: int) -> tuple[float, int]:
    try:
        import webrtcvad
    except Exception:
        return float("nan"), 0
    if sr != SAMPLE_RATE or y.size == 0:
        return float("nan"), 0
    vad = webrtcvad.Vad(2)
    frame_len = int(sr * 0.03)
    total = 0
    speech = 0
    pcm = np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes()
    bytes_per_frame = frame_len * 2
    for start in range(0, len(pcm) - bytes_per_frame + 1, bytes_per_frame):
        frame = pcm[start : start + bytes_per_frame]
        total += 1
        if vad.is_speech(frame, sr):
            speech += 1
    return (speech / total if total else float("nan")), speech


def spectral_flatness(y: np.ndarray) -> float:
    if y.size < 512:
        return float("nan")
    _freqs, _times, spec = signal.spectrogram(y, fs=SAMPLE_RATE, nperseg=400, noverlap=240, mode="magnitude")
    spec = np.maximum(spec, 1e-10)
    geometric = np.exp(np.mean(np.log(spec), axis=0))
    arithmetic = np.mean(spec, axis=0)
    return float(np.nanmedian(geometric / np.maximum(arithmetic, 1e-10)))


def quality_for_audio(path: Path | None, title: object, transcript: object, natural_speech_policy: str = "strict") -> tuple[str, str, dict[str, object]]:
    flags: list[str] = []
    metrics: dict[str, object] = {}
    if path is None or not path.exists():
        return "rejected_quality", "missing_target_audio", metrics
    y, sr = read_wav(path)
    duration = len(y) / sr if sr else 0.0
    rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
    clip_ratio = float(np.mean(np.abs(y) >= 0.999)) if y.size else 0.0
    speech_ratio, speech_frames = vad_speech_ratio(y, sr)
    flatness = spectral_flatness(y)
    metrics.update(
        {
            "quality_duration_sec": round(duration, 6),
            "quality_rms": round(rms, 8),
            "quality_clip_ratio": round(clip_ratio, 8),
            "quality_speech_ratio": round(float(speech_ratio), 6) if math.isfinite(speech_ratio) else None,
            "quality_speech_frames": speech_frames,
            "quality_spectral_flatness": round(float(flatness), 8) if math.isfinite(flatness) else None,
        }
    )
    if duration <= 0.08:
        flags.append("target_too_short")
    if rms < 0.004:
        flags.append("low_rms")
    if clip_ratio > 0.005:
        flags.append("clipping")
    if math.isfinite(speech_ratio) and speech_ratio < 0.10:
        flags.append("low_speech_ratio")
    if natural_speech_policy == "strict":
        natural_status, natural_reason = natural_speech_filter(title, transcript)
        if natural_status != "pass":
            flags.append(natural_reason or "unnatural_content")
    if any(flag in flags for flag in ["target_too_short", "low_rms", "clipping", "low_speech_ratio"]):
        return "rejected_quality", ";".join(flags), metrics
    if flags:
        return "needs_audit", ";".join(flags), metrics
    return "accepted_auto", "", metrics


def occurrence_id(video_id: str, start: float, source: str) -> str:
    digest = hashlib.md5(f"{video_id}:{start:.3f}:{source}".encode("utf-8")).hexdigest()[:8]
    return f"yt_{slugify_keyword(video_id)}_{int(round(start * 1000)):08d}_{digest}"


def collect_from_audio_row(row: pd.Series, model, config: KeywordConfig, versions: str, run_id: str) -> list[dict[str, object]]:
    row_data = row.to_dict()
    video_id = clean_text(row.get("video_id")) or slugify_keyword(row.get("occurrence_id") or row.get("title") or "audio")
    source_path_text = clean_text(row.get("audio_path") or row.get("source_clip_path") or row.get("context_clip_path") or row.get("target_clip_path"))
    if not source_path_text:
        return []
    source_path = Path(source_path_text)
    if not source_path.exists():
        return []
    source_offset = finite_float(row.get("excerpt_start")) or 0.0
    if clean_text(row.get("audio_path")):
        source_kind = "downloaded_full_audio"
    elif clean_text(row.get("context_clip_path")):
        source_kind = "context_clip_path"
    else:
        source_kind = "source_clip_path"
    duration = audio_duration(source_path)
    transcript_start = finite_float(row.get("transcript_keyword_start"))
    transcript_end = finite_float(row.get("transcript_keyword_end"))
    transcript_status = clean_text(row.get("transcript_keyword_status"))
    transcribe_path = source_path
    transcribe_offset = source_offset
    transcribe_source_kind = source_kind
    if clean_text(row.get("audio_path")) and transcript_start is not None and transcript_end is not None and transcript_end > transcript_start:
        probe_start = max(0.0, transcript_start - CONTEXT_HALF_SEC - 1.0)
        probe_end = min(duration, transcript_end + CONTEXT_HALF_SEC + 1.0)
        probe_path = config.tmp_dir / "caption_probe_audio" / f"{slugify_keyword(video_id)}_{int(round(probe_start * 1000)):08d}.wav"
        if write_audio_window(source_path, probe_path, probe_start, probe_end):
            transcribe_path = probe_path
            transcribe_offset = source_offset + probe_start
            transcribe_source_kind = "caption_cue_probe_audio"
    elif clean_text(row.get("audio_path")) and duration > 900 and transcript_status == "keyword_absent":
        return []
    hits, asr_full_text = transcribe_keyword_hits(model, transcribe_path, config)
    records: list[dict[str, object]] = []
    duration = audio_duration(transcribe_path)
    for hit_index, hit in enumerate(hits):
        start = finite_float(hit.get("asr_keyword_start"))
        end = finite_float(hit.get("asr_keyword_end"))
        if start is None or end is None or end <= start:
            continue
        global_start = transcribe_offset + start
        global_end = transcribe_offset + end
        center = (start + end) / 2.0
        target_start = max(0.0, start - TARGET_PAD_SEC)
        target_end = min(duration, end + TARGET_PAD_SEC)
        context_start = max(0.0, center - CONTEXT_HALF_SEC)
        context_end = min(duration, center + CONTEXT_HALF_SEC)
        occ_id = occurrence_id(video_id, global_start, clean_text(hit.get("transcript_source")) or source_kind)
        target_path = config.capture_dir / "target_audio" / f"{occ_id}_target.wav"
        context_path = config.capture_dir / "context_audio" / f"{occ_id}_context.wav"
        png_path = config.capture_dir / "spectrograms" / f"{occ_id}_spectrogram.png"
        target_ok = write_audio_window(transcribe_path, target_path, target_start, target_end)
        context_ok = write_audio_window(transcribe_path, context_path, context_start, context_end)
        png_ok = write_spectrogram(
            transcribe_path,
            png_path,
            context_start,
            context_end,
            [(start, end, "ASR keyword", "#c83e4d"), (target_start, target_end, "target", "#2d6cdf")],
        )
        quality_status, quality_flags, metrics = quality_for_audio(
            target_path if target_ok else None,
            row_data.get("title", ""),
            hit.get("asr_keyword_segment_text", ""),
            config.natural_speech_policy,
        )
        if clean_text(row_data.get("official_filter_status")) not in {"", "pass"}:
            quality_status = "rejected_quality"
            quality_flags = ";".join([q for q in [quality_flags, "official_filter_not_pass"] if q])
        asr_status = clean_text(hit.get("asr_keyword_status"))
        audio_supported = asr_status in {"keyword_exact", "keyword_variant"}
        if not audio_supported:
            quality_status = "rejected_quality"
            quality_flags = ";".join([q for q in [quality_flags, "audio_keyword_not_supported"] if q])
        record = dict(row_data)
        record.update(
            {
                "occurrence_id": occ_id,
                "video_id": video_id,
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
                "source_audio_kind": transcribe_source_kind,
                "source_audio_path": str(transcribe_path.resolve()),
                "source_audio_global_offset": round(transcribe_offset, 6),
                "quality_status": quality_status,
                "quality_flags": quality_flags,
                "duplicate_group_id": f"{video_id}:{int(round(global_start))}",
                "manual_audit_status": "",
                "collection_run_id": run_id,
                "processed_at": now_iso(),
                "tool_versions": versions,
                "occurrence_index_in_video": hit_index,
                "asr_model": json_loads(versions).get("asr_model", ""),
            }
        )
        record.update(metrics)
        records.append(record)
    return records


def row_by_video(videos: pd.DataFrame) -> dict[str, dict[str, object]]:
    if videos.empty or "video_id" not in videos.columns:
        return {}
    out: dict[str, dict[str, object]] = {}
    for row in videos.to_dict("records"):
        video_id = clean_text(row.get("video_id"))
        if video_id and video_id not in out:
            out[video_id] = row
    return out


def existing_verified_attempts(candidates: pd.DataFrame) -> set[str]:
    if candidates.empty or "download_attempt_id" not in candidates.columns:
        return set()
    return set(candidates["download_attempt_id"].fillna("").astype(str).tolist())


def verify_cut(config: KeywordConfig, limit: int, asr_model: str, run_id: str, delete_source_audio: bool, hydrate_metadata: bool = False) -> pd.DataFrame:
    config.ensure_dirs()
    attempts = read_table(config.attempts_path)
    videos = read_table(config.videos_path)
    existing = read_optional(config.candidates_path)
    verified = existing_verified_attempts(existing)
    if verified and not existing.empty and not videos.empty and "transcript_keyword_start" in videos.columns:
        cue_start = videos["transcript_keyword_start"].fillna("").astype(str)
        cue_videos = set(videos.loc[cue_start.ne(""), "video_id"].fillna("").astype(str).tolist())
        if cue_videos and {"video_id", "download_attempt_id", "quality_flags"}.issubset(existing.columns):
            nohit = existing["quality_flags"].fillna("").astype(str).str.contains("no_audio_keyword_detected", regex=False)
            cue_nohit_attempts = set(
                existing.loc[nohit & existing["video_id"].fillna("").astype(str).isin(cue_videos), "download_attempt_id"].fillna("").astype(str).tolist()
            )
            verified -= cue_nohit_attempts
    ok = attempts[attempts["download_status"].fillna("").astype(str).eq("ok")].copy()
    ok = ok[ok["audio_path"].fillna("").astype(str).map(lambda p: bool(p) and Path(p).exists())].copy()
    if verified:
        ok = ok[~ok["download_attempt_id"].fillna("").astype(str).isin(verified)].copy()
    if limit:
        ok = ok.head(limit).copy()
    model = load_model(asr_model)
    versions = tool_versions(asr_model)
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
        if hydrate_metadata:
            patch = hydrated_metadata_patch(row_data)
            if clean_text(patch.get("metadata_hydration_status")) == "ok":
                row_data.update(patch)
        found = collect_from_audio_row(pd.Series(row_data), model, config, versions, run_id)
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
                    "collection_run_id": run_id,
                    "processed_at": now_iso(),
                }
            ]
        for record in found:
            record["download_attempt_id"] = attempt_id
            record["download_status"] = "ok"
            record["attempt_count"] = clean_text(getattr(attempt, "attempt_count", ""))
            record["collection_run_id"] = run_id
            record["processed_at"] = now_iso()
            if delete_source_audio:
                record["source_full_audio_deleted"] = "true"
            else:
                record["source_full_audio_deleted"] = "false"
            occ_id = clean_text(record.get("occurrence_id"))
            if occ_id and occ_id not in seen_occ:
                seen_occ.add(occ_id)
                records.append(record)
        if delete_source_audio:
            audio_path = Path(clean_text(getattr(attempt, "audio_path", "")))
            if audio_path.exists():
                audio_path.unlink()
        out = pd.concat([existing, pd.DataFrame.from_records(records)], ignore_index=True, sort=False).drop_duplicates("occurrence_id", keep="first")
        out = add_keyword_columns(out, config)
        sort_cols = [col for col in ["video_id", "asr_keyword_start", "occurrence_id"] if col in out.columns]
        if sort_cols:
            out = out.sort_values(sort_cols).reset_index(drop=True)
        write_frame(out, config.candidates_path)
        accepted = out[out["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy()
        write_frame(accepted, config.accepted_path)
        summarize_query_feedback(config)
        write_review(out, config.review_path)
        print(f"verify {idx:,}/{len(ok):,} video={video_id} found={len(found):,}")
    final = read_optional(config.candidates_path)
    if final.empty:
        final = pd.DataFrame.from_records(records)
    accepted = final[final["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy() if "quality_status" in final.columns else pd.DataFrame()
    write_frame(add_keyword_columns(final, config), config.candidates_path)
    write_frame(add_keyword_columns(accepted, config), config.accepted_path)
    summarize_query_feedback(config)
    write_review(final, config.review_path)
    print(f"candidates rows: {len(final):,}")
    print(f"accepted rows: {len(accepted):,}")
    if len(final) and "quality_status" in final.columns:
        print(final["quality_status"].value_counts(dropna=False).to_string())
    return final


def verify_table(config: KeywordConfig, input_path: Path, limit: int, asr_model: str, run_id: str) -> pd.DataFrame:
    config.ensure_dirs()
    source = read_table(input_path)
    if limit:
        source = source.head(limit).copy()
    model = load_model(asr_model)
    versions = tool_versions(asr_model)
    records: list[dict[str, object]] = []
    for idx, row in enumerate(source.itertuples(index=False), 1):
        row_dict = row._asdict()
        found = collect_from_audio_row(pd.Series(row_dict), model, config, versions, run_id)
        if not found:
            found = [
                {
                    **row_dict,
                    "occurrence_id": f"table_nohit_{idx}",
                    "quality_status": "rejected_quality",
                    "quality_flags": "no_audio_keyword_detected",
                    "audio_keyword_supported": "false",
                    "asr_keyword_status": "keyword_absent",
                    "collection_run_id": run_id,
                    "processed_at": now_iso(),
                }
            ]
        records.extend(found)
        print(f"verify-table {idx}/{len(source)} rows_found={len(found)}")
    out = add_keyword_columns(pd.DataFrame.from_records(records), config)
    if not out.empty:
        out = out.drop_duplicates("occurrence_id", keep="first")
        sort_cols = [col for col in ["video_id", "asr_keyword_start", "occurrence_id"] if col in out.columns]
        out = out.sort_values(sort_cols).reset_index(drop=True) if sort_cols else out.reset_index(drop=True)
    accepted = out[out["quality_status"].fillna("").astype(str).eq("accepted_auto")].copy() if "quality_status" in out.columns else pd.DataFrame()
    write_frame(out, config.candidates_path)
    write_frame(accepted, config.accepted_path)
    summarize_query_feedback(config)
    write_review(out, config.review_path)
    print(f"wrote candidates {len(out):,} -> {config.candidates_path}")
    print(f"wrote accepted {len(accepted):,} -> {config.accepted_path}")
    print(f"review -> {config.review_path}")
    return out


def _query_group_cols(df: pd.DataFrame) -> list[str]:
    return [col for col in ["search_query", "query_family", "query_generator", "semantic_context", "policy_profile"] if col in df.columns]


def _video_query_frame(videos: pd.DataFrame) -> pd.DataFrame:
    cols = [
        col
        for col in [
            "video_id",
            "search_query",
            "query_family",
            "query_generator",
            "query_rank_score",
            "budget_weight",
            "requires_keyword_in_title",
            "semantic_context",
            "policy_profile",
        ]
        if col in videos.columns
    ]
    if not cols or "video_id" not in cols:
        return pd.DataFrame(columns=["video_id"])
    return videos[cols].drop_duplicates("video_id", keep="first").copy()


def summarize_query_feedback(config: KeywordConfig) -> pd.DataFrame:
    videos = read_optional(config.videos_path)
    attempts = read_optional(config.attempts_path)
    candidates = read_optional(config.candidates_path)
    if videos.empty:
        return pd.DataFrame()

    video_query = _video_query_frame(videos)
    group_cols = _query_group_cols(videos)
    discovered = videos.groupby(group_cols, dropna=False).size().rename("discovered").reset_index() if group_cols else pd.DataFrame()

    if not attempts.empty and "video_id" in attempts.columns:
        attempts_m = attempts.merge(video_query, on="video_id", how="left", suffixes=("", "_video"))
        for col in ["search_query", "query_family", "query_generator", "semantic_context", "policy_profile"]:
            video_col = f"{col}_video"
            if video_col in attempts_m.columns:
                attempts_m[col] = attempts_m.get(col, "").fillna("")
                attempts_m[col] = attempts_m[col].where(attempts_m[col].astype(str).ne(""), attempts_m[video_col])
        attempt_group_cols = _query_group_cols(attempts_m)
        downloaded = attempts_m[attempts_m["download_status"].fillna("").astype(str).eq("ok")].groupby(attempt_group_cols, dropna=False).size().rename("downloaded").reset_index() if attempt_group_cols else pd.DataFrame()
        failed = attempts_m[~attempts_m["download_status"].fillna("").astype(str).eq("ok")].groupby(attempt_group_cols, dropna=False).size().rename("download_failed").reset_index() if attempt_group_cols else pd.DataFrame()
    else:
        downloaded = pd.DataFrame()
        failed = pd.DataFrame()

    if not candidates.empty:
        candidates_m = candidates.copy()
        if "video_id" in candidates_m.columns and not video_query.empty:
            candidates_m = candidates_m.merge(video_query, on="video_id", how="left", suffixes=("", "_video"))
            for col in ["search_query", "query_family", "query_generator", "semantic_context", "policy_profile"]:
                video_col = f"{col}_video"
                if video_col in candidates_m.columns:
                    if col not in candidates_m.columns:
                        candidates_m[col] = ""
                    candidates_m[col] = candidates_m[col].fillna("")
                    candidates_m[col] = candidates_m[col].where(candidates_m[col].astype(str).ne(""), candidates_m[video_col])
        candidate_group_cols = _query_group_cols(candidates_m)
        if candidate_group_cols:
            supported = candidates_m["audio_keyword_supported"].map(lambda value: value is True or clean_text(value).casefold() == "true") if "audio_keyword_supported" in candidates_m.columns else pd.Series(False, index=candidates_m.index)
            asr_hits = candidates_m[supported].groupby(candidate_group_cols, dropna=False).size().rename("asr_hits").reset_index()
            accepted = candidates_m[candidates_m["quality_status"].fillna("").astype(str).eq("accepted_auto")].groupby(candidate_group_cols, dropna=False).size().rename("accepted").reset_index()
            needs_audit = candidates_m[candidates_m["quality_status"].fillna("").astype(str).eq("needs_audit")].groupby(candidate_group_cols, dropna=False).size().rename("needs_audit").reset_index()
            rejected = candidates_m[candidates_m["quality_status"].fillna("").astype(str).eq("rejected_quality")].groupby(candidate_group_cols, dropna=False).size().rename("rejected_quality").reset_index()
            nohit = candidates_m[candidates_m["asr_keyword_status"].fillna("").astype(str).eq("keyword_absent")].groupby(candidate_group_cols, dropna=False).size().rename("asr_nohit").reset_index()
        else:
            asr_hits = accepted = needs_audit = rejected = nohit = pd.DataFrame()
    else:
        asr_hits = accepted = needs_audit = rejected = nohit = pd.DataFrame()

    frames = [frame for frame in [discovered, downloaded, failed, asr_hits, accepted, needs_audit, rejected, nohit] if not frame.empty]
    if not frames:
        return pd.DataFrame()
    merge_cols = unique_values(col for frame in frames for col in _query_group_cols(frame))
    normalized_frames = []
    for frame in frames:
        normalized = frame.copy()
        for col in merge_cols:
            if col not in normalized.columns:
                normalized[col] = ""
        normalized_frames.append(normalized)
    out = normalized_frames[0]
    for frame in normalized_frames[1:]:
        out = out.merge(frame, on=merge_cols, how="outer") if merge_cols else out
    count_cols = ["discovered", "downloaded", "download_failed", "asr_hits", "accepted", "needs_audit", "rejected_quality", "asr_nohit"]
    for col in count_cols:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    out["accepted_per_download"] = out.apply(lambda row: round(row["accepted"] / row["downloaded"], 6) if row["downloaded"] else 0.0, axis=1)
    out["asr_hit_per_download"] = out.apply(lambda row: round(row["asr_hits"] / row["downloaded"], 6) if row["downloaded"] else 0.0, axis=1)
    sort_cols = [col for col in ["accepted", "asr_hits", "downloaded", "discovered"] if col in out.columns]
    out = out.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True) if sort_cols else out.reset_index(drop=True)
    try:
        write_frame(out, config.query_feedback_path)
    except PermissionError as exc:
        print(f"query feedback not written: {type(exc).__name__}:{exc}")
    return out


def relative_src(path_text: object, base: Path) -> str:
    text = clean_text(path_text)
    if not text:
        return ""
    path = Path(text)
    if not path.exists():
        return ""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        return path.resolve().as_posix()


def audio_tag(path_text: object, base: Path) -> str:
    src = relative_src(path_text, base)
    if not src:
        return ""
    return f'<audio controls preload="none" src="{html.escape(src)}"></audio>'


def img_tag(path_text: object, base: Path) -> str:
    src = relative_src(path_text, base)
    if not src:
        return ""
    return f'<img src="{html.escape(src)}" style="max-width:420px">'


def write_review(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = out_path.parent
    rows = [
        "<!doctype html><meta charset='utf-8'>",
        "<style>body{font-family:Arial,sans-serif;margin:18px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px;vertical-align:top;font-size:13px}audio{width:260px}img{display:block}</style>",
        "<h1>Keyword Audio Verification Review</h1>",
    ]
    if df.empty:
        rows.append("<p>No rows.</p>")
        out_path.write_text("\n".join(rows), encoding="utf-8")
        return
    summary_cols = [col for col in ["quality_status", "audio_keyword_supported", "download_status", "metadata_quality"] if col in df.columns]
    if summary_cols:
        rows.append("<pre>" + html.escape(df.groupby(summary_cols, dropna=False).size().to_string()) + "</pre>")
    rows.append("<table><thead><tr><th>ID / metadata</th><th>ASR keyword</th><th>target</th><th>context</th><th>spectrogram</th><th>quality / queue</th></tr></thead><tbody>")
    for row in df.itertuples(index=False):
        status = clean_text(getattr(row, "quality_status", ""))
        cls = "ok" if status == "accepted_auto" else ("audit" if status == "needs_audit" else "bad")
        target = getattr(row, "target_clip_path", "")
        context = getattr(row, "context_clip_path", "")
        png = getattr(row, "spectrogram_path", "")
        rows.append(
            "<tr>"
            f"<td><b>{html.escape(clean_text(getattr(row, 'occurrence_id', '')))}</b><br>"
            f"{html.escape(clean_text(getattr(row, 'title', '')))}<br>"
            f"{html.escape(clean_text(getattr(row, 'uploader', '')))}<br>"
            f"{html.escape(clean_text(getattr(row, 'url', '')))}<br>"
            f"meta={html.escape(clean_text(getattr(row, 'metadata_quality', '')))}</td>"
            f"<td><b>{html.escape(clean_text(getattr(row, 'asr_keyword_status', '')))}</b><br>"
            f"{html.escape(clean_text(getattr(row, 'asr_keyword_text', '')))}<br>"
            f"{html.escape(str(getattr(row, 'asr_keyword_start', '')))}-{html.escape(str(getattr(row, 'asr_keyword_end', '')))}<br>"
            f"{html.escape(clean_text(getattr(row, 'asr_keyword_segment_text', '')))}</td>"
            f"<td>{audio_tag(target, base)}</td>"
            f"<td>{audio_tag(context, base)}</td>"
            f"<td>{img_tag(png, base)}</td>"
            f"<td>{html.escape(status)}<br>{html.escape(clean_text(getattr(row, 'quality_flags', '')))}<br>"
            f"download={html.escape(clean_text(getattr(row, 'download_status', '')))}<br>"
            f"attempt={html.escape(str(getattr(row, 'attempt_count', '')))}<br>"
            f"query={html.escape(clean_text(getattr(row, 'search_query', '')))}<br>"
            f"query_family={html.escape(clean_text(getattr(row, 'query_family', '')))}<br>"
            f"query_generator={html.escape(clean_text(getattr(row, 'query_generator', '')))}<br>"
            f"policy={html.escape(clean_text(getattr(row, 'policy_profile', '')))}<br>"
            f"group={html.escape(clean_text(getattr(row, 'duplicate_group_id', '')))}</td>"
            "</tr>"
        )
    rows.append("</tbody></table>")
    out_path.write_text("\n".join(rows), encoding="utf-8")


def validate(config: KeywordConfig, allow_empty_accepted: bool = False) -> None:
    candidates = read_optional(config.candidates_path)
    accepted = read_optional(config.accepted_path)
    failures: list[str] = []
    if accepted.empty:
        message = "accepted is empty"
        if allow_empty_accepted:
            print(f"VALIDATION WARNING: {message}")
        else:
            failures.append(message)
    else:
        supported = accepted["audio_keyword_supported"].map(lambda value: value is True or clean_text(value).casefold() == "true")
        if not supported.all():
            failures.append("accepted contains audio_keyword_supported != true")
        allowed = {"keyword_exact", "keyword_variant"}
        if not accepted["asr_keyword_status"].fillna("").astype(str).isin(allowed).all():
            failures.append("accepted contains unsupported asr_keyword_status")
        invalid_keyword_rows = []
        for idx, row in accepted.iterrows():
            text = clean_text(row.get("asr_keyword_text") or row.get("asr_keyword_segment_text"))
            status, _ = keyword_status(text, config)
            if status not in allowed:
                invalid_keyword_rows.append(idx)
        if invalid_keyword_rows:
            failures.append(f"accepted asr_keyword_text not matching keyword/variants: {len(invalid_keyword_rows)}")
        for col in ["target_clip_path", "context_clip_path", "spectrogram_path"]:
            if col not in accepted.columns:
                failures.append(f"accepted missing column {col}")
                continue
            missing = int((~accepted[col].fillna("").astype(str).map(lambda p: bool(p) and Path(p).exists())).sum())
            if missing:
                failures.append(f"accepted missing existing {col}: {missing}")
        for col in ["keyword", "keyword_slug", "keyword_variants", "keyword_queries", "video_id", "url", "title", "uploader", "duration", "search_query"]:
            if col not in accepted.columns:
                failures.append(f"accepted missing column {col}")
        if "duplicate_group_id" in accepted.columns:
            dupes = int(accepted.duplicated("duplicate_group_id").sum())
            if dupes:
                failures.append(f"duplicate_group_id duplicates: {dupes}")
    print(f"candidates rows: {len(candidates):,}")
    print(f"accepted rows: {len(accepted):,}")
    if len(accepted):
        print(accepted["asr_keyword_status"].value_counts(dropna=False).to_string())
    if failures:
        print("VALIDATION FAILED")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("VALIDATION OK")
