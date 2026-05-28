from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
import time
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from youtube_keyword_core import (
    KeywordConfig,
    allow_org_filter_download,
    discover_scrapling,
    discover_ytdlp,
    download_allowed_official_statuses,
    download_queue,
    hydrate_metadata_rows,
    hydrate_transcripts,
    now_stamp,
    read_optional,
    select_download_targets,
    summarize_query_feedback,
    validate,
    verify_cut,
)
from youtube_keyword_strategy import (
    DEFAULT_POLICY_PROFILE,
    StrategyKeywordSpec,
    generate_query_table,
    load_keyword_specs,
    policy_values,
    query_rows_to_records,
    slugify_keyword,
    unique_values,
)


DEFAULT_BASE_DIR = Path("data/youtube/keywords2")


@dataclass(frozen=True)
class KeywordSpec:
    keyword: str
    slug: str
    variants: tuple[str, ...]
    queries: tuple[str, ...]
    policy_profile: str = DEFAULT_POLICY_PROFILE
    query_budget: int = 0
    rescue_enabled: bool = False


KEYWORD_SPECS: tuple[KeywordSpec, ...] = (
    KeywordSpec("무한리필", "unlimited_refill", ("무한 리필", "무한리", "무알리"), ("무한리필 먹방", "무한 리필 맛집", "무한리필 후기", "무한리필 갔는데")),
    KeywordSpec("신라면", "shinramyun", ("신라면이", "신라면을", "실라면"), ("신라면 먹방", "신라면 리뷰", "신라면 라면")),
    KeywordSpec("생산량", "production_volume", ("생산냥",), ("생산량", "생산량 증가", "생산량 감소", "생산량 분석")),
    KeywordSpec("공권력", "state_power", ("공권녁",), ("공권력", "공권력 논란", "공권력 행사")),
    KeywordSpec("상견례", "sanggyeollye", ("상견녜",), ("상견례 브이로그", "상견례 후기", "상견례 준비")),
    KeywordSpec("횡단로", "crosswalk_road", ("횡단노", "횡달로", "행단로", "헹단로", "흥단로", "흥단노"), ("횡단로", "횡단로 사고", "횡단로 건너")),
    KeywordSpec("입원료", "hospitalization_fee", ("입원뇨", "입원여", "입원요"), ("입원료", "입원료 보험", "입원료 병원비")),
    KeywordSpec("온라인", "online", ("올라인",), ("온라인 수업", "온라인 쇼핑", "온라인으로")),
    KeywordSpec("원룸", "one_room", ("월룸",), ("원룸 브이로그", "원룸 구하기", "원룸 투어", "원룸 자취")),
    KeywordSpec("선릉", "seolleung", ("설릉", "선능"), ("선릉 맛집", "선릉역", "선릉 브이로그")),
    KeywordSpec("대관령", "daegwallyeong", ("대괄령",), ("대관령 여행", "대관령 브이로그", "대관령 양떼목장")),
    KeywordSpec("신라", "silla", ("실라",), ("신라 역사", "신라 시대", "신라 여행")),
    KeywordSpec("논란", "controversy", ("놀란",), ("논란", "논란 정리", "논란 이야기")),
    KeywordSpec("언론", "press_media", ("얼론",), ("언론", "언론 이야기", "언론 보도")),
    KeywordSpec("난리", "uproar", ("난리난", "난리남", "난리났다"), ("난리났다", "난리 난", "난리 브이로그")),
    KeywordSpec("칼날", "blade_edge", ("칼랄",), ("칼날 리뷰", "칼날 교체", "칼날 관리")),
    KeywordSpec("물놀이", "water_play", ("물로리",), ("물놀이 브이로그", "물놀이 여행", "물놀이 준비")),
    KeywordSpec("달나라", "moon_country", ("달라라",), ("달나라", "달나라 이야기", "달나라 토끼")),
    KeywordSpec("노근리", "nogeunri", ("노글리",), ("노근리", "노근리 사건", "노근리 이야기")),
    KeywordSpec("음운론", "phonology", ("음울론", "음은론", "음문론", "음원론", "의문론", "음음론", "음문"), ("음운론", "음운론 강의", "음운론 공부")),
)


def convert_strategy_spec(spec: StrategyKeywordSpec) -> KeywordSpec:
    return KeywordSpec(
        keyword=spec.keyword,
        slug=spec.slug,
        variants=spec.variants,
        queries=spec.manual_queries or (spec.keyword,),
        policy_profile=spec.policy_profile,
        query_budget=spec.query_budget,
        rescue_enabled=spec.rescue_enabled,
    )


def specs_from_config(path_text: str) -> list[KeywordSpec]:
    if not path_text:
        return list(KEYWORD_SPECS)
    return [convert_strategy_spec(spec) for spec in load_keyword_specs(Path(path_text))]


def selected_specs(names: list[str], config_path: str = "") -> list[KeywordSpec]:
    available = specs_from_config(config_path)
    if not names:
        return list(available)
    wanted = set(names)
    specs = [spec for spec in available if spec.keyword in wanted or spec.slug in wanted]
    missing = wanted - {spec.keyword for spec in specs} - {spec.slug for spec in specs}
    if missing and not config_path:
        specs.extend(KeywordSpec(keyword=item, slug=slugify_keyword(item), variants=(), queries=(item,)) for item in sorted(missing))
        missing = set()
    if missing:
        raise SystemExit(f"unknown keyword/spec: {', '.join(sorted(missing))}")
    return specs


def config_for(spec: KeywordSpec, args: argparse.Namespace, write: bool = True) -> KeywordConfig:
    profile = getattr(args, "policy_profile", "") or spec.policy_profile or DEFAULT_POLICY_PROFILE
    policy = policy_values(profile)
    config = KeywordConfig(
        keyword=spec.keyword,
        variants=[spec.keyword, *spec.variants],
        queries=list(spec.queries),
        slug=spec.slug,
        base_dir=Path(args.base_dir),
        namespace=args.namespace,
        policy_profile=profile,
        official_policy=str(policy["official_policy"]),
        uncertain_official_policy=str(policy["uncertain_official_policy"]),
        natural_speech_policy=str(policy["natural_speech_policy"]),
        accept_subtitle_only=bool(policy["accept_subtitle_only"]),
    )
    if write:
        config.write_config()
    return config


def status_for(config: KeywordConfig) -> dict[str, object]:
    videos = read_optional(config.videos_path)
    attempts = read_optional(config.attempts_path)
    candidates = read_optional(config.candidates_path)
    accepted = read_optional(config.accepted_path)
    feedback = read_optional(config.query_feedback_path)
    ok_downloads = int((attempts["download_status"].fillna("").astype(str) == "ok").sum()) if "download_status" in attempts.columns else 0
    pending_verify = 0
    if len(attempts) and "download_attempt_id" in attempts.columns:
        verified = set(candidates["download_attempt_id"].fillna("").astype(str)) if "download_attempt_id" in candidates.columns else set()
        ok = attempts[attempts["download_status"].fillna("").astype(str).eq("ok")]
        pending_verify = int((~ok["download_attempt_id"].fillna("").astype(str).isin(verified)).sum())
    candidate_videos = int((videos["candidate_status"].fillna("").astype(str) == "candidate").sum()) if "candidate_status" in videos.columns else 0
    feedback_nohit = int(pd.to_numeric(feedback.get("asr_nohit", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()) if not feedback.empty else 0
    feedback_hits = int(pd.to_numeric(feedback.get("asr_hits", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()) if not feedback.empty else 0
    candidate_hits = 0
    candidate_nohit = 0
    if not candidates.empty:
        if "audio_keyword_supported" in candidates.columns:
            supported = candidates["audio_keyword_supported"].map(lambda value: value is True or str(value).casefold() == "true")
            candidate_hits = int(supported.sum())
        if "asr_keyword_status" in candidates.columns:
            candidate_nohit = int(candidates["asr_keyword_status"].fillna("").astype(str).eq("keyword_absent").sum())
    asr_nohit = max(feedback_nohit, candidate_nohit)
    asr_hits = max(feedback_hits, candidate_hits)
    tier_counts: dict[str, int] = {}
    if not videos.empty:
        try:
            ranked = select_download_targets(
                videos,
                attempts,
                limit=0,
                selection_mode="priority",
                allowed_official_statuses=download_allowed_official_statuses(config),
                allow_org_filter=allow_org_filter_download(config),
                query_feedback=feedback,
                include_low_likelihood=True,
                include_audit_candidates=True,
            )
            if "download_decision_tier" in ranked.columns:
                tier_counts = {str(key): int(value) for key, value in ranked["download_decision_tier"].value_counts(dropna=False).items()}
        except Exception:
            tier_counts = {}
    return {
        "keyword": config.keyword,
        "slug": config.slug,
        "videos": len(videos),
        "candidate_videos": candidate_videos,
        "download_ok": ok_downloads,
        "pending_verify": pending_verify,
        "candidate_rows": len(candidates),
        "accepted_rows": len(accepted),
        "accepted_videos": int(accepted["video_id"].nunique()) if "video_id" in accepted.columns else 0,
        "asr_hits": asr_hits,
        "asr_nohit": asr_nohit,
        "nohit_rate": round(asr_nohit / len(candidates), 3) if len(candidates) else 0.0,
        "priority_audio_probe": tier_counts.get("priority_audio_probe", 0),
        "normal": tier_counts.get("normal", 0),
        "audit_only": tier_counts.get("audit_only", 0),
        "skip_low_likelihood": tier_counts.get("skip_low_likelihood", 0),
        "review": str(config.review_path),
    }


def report(specs: list[KeywordSpec], args: argparse.Namespace) -> pd.DataFrame:
    rows = [status_for(config_for(spec, args, write=False)) for spec in specs]
    out = pd.DataFrame(rows).sort_values(["accepted_rows", "keyword"], ascending=[False, True])
    report_dir = Path(args.base_dir) / "_reports"
    report_path = report_dir / "keyword_collection_status.csv"
    wrote = False
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(report_path, index=False, encoding="utf-8-sig")
        wrote = True
    except PermissionError as exc:
        print(f"report csv not written: {type(exc).__name__}:{exc}")
    print(out.to_string(index=False))
    if wrote:
        print(f"wrote {report_path}")
    return out


def strategy_spec(spec: KeywordSpec, args: argparse.Namespace) -> StrategyKeywordSpec:
    profile = getattr(args, "policy_profile", "") or spec.policy_profile or DEFAULT_POLICY_PROFILE
    return StrategyKeywordSpec(
        keyword=spec.keyword,
        slug=spec.slug,
        variants=tuple(unique_values(spec.variants)),
        manual_queries=tuple(unique_values(spec.queries)),
        policy_profile=profile,
        query_budget=spec.query_budget,
        rescue_enabled=spec.rescue_enabled or bool(getattr(args, "rescue_low_yield", False)),
    )


def collect_queries(spec: KeywordSpec, args: argparse.Namespace) -> list[dict[str, object]]:
    strategy = getattr(args, "query_strategy", "manual")
    if getattr(args, "expand_queries", False) and strategy == "manual":
        strategy = "rule"
    query_rows = generate_query_table(
        strategy_spec(spec, args),
        strategy=strategy,
        rescue_low_yield=bool(getattr(args, "rescue_low_yield", False)),
        embedding_model=getattr(args, "embedding_model", ""),
    )
    return query_rows_to_records(query_rows)


def run_discover(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        print(f"\n[{idx}/{len(specs)}] discover {spec.keyword} ({spec.slug})")
        queries = collect_queries(spec, args)
        print(f"queries={len(queries)} strategy={getattr(args, 'query_strategy', 'manual')}")
        if args.method == "scrapling":
            discover_scrapling(
                config=config,
                queries=queries,
                search_limit=args.search_limit,
                append=True,
                timeout=args.timeout,
                stealth=args.stealth,
                sleep_between_queries=args.sleep_between_queries,
            )
        else:
            discover_ytdlp(
                config=config,
                queries=queries,
                search_limit=args.search_limit,
                append=True,
                sleep_between_queries=args.sleep_between_queries,
            )
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def run_download(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        current = status_for(config)
        if int(current["accepted_rows"]) >= args.target_accepted:
            print(f"\n[{idx}/{len(specs)}] skip download {spec.keyword}: accepted={current['accepted_rows']} target={args.target_accepted}")
            continue
        print(f"\n[{idx}/{len(specs)}] download {spec.keyword} ({spec.slug})")
        download_queue(
            config=config,
            limit=args.limit,
            sleep_min=args.sleep_min,
            sleep_max=args.sleep_max,
            cooldown_hours_min=args.cooldown_hours_min,
            cooldown_hours_max=args.cooldown_hours_max,
            ignore_cooldown=args.ignore_cooldown,
            run_id=args.run_id or now_stamp(),
            selection_mode=args.selection_mode,
        )
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def run_dry_run_download(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    report_dir = Path(args.base_dir) / "_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[pd.DataFrame] = []
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=False)
        videos = read_optional(config.videos_path)
        attempts = read_optional(config.attempts_path)
        if videos.empty:
            print(f"\n[{idx}/{len(specs)}] dry-run {spec.keyword}: no discovered videos")
            continue
        feedback = summarize_query_feedback(config)
        ranked = select_download_targets(
            videos,
            attempts,
            limit=0,
            selection_mode=args.selection_mode,
            allowed_official_statuses=download_allowed_official_statuses(config),
            allow_org_filter=allow_org_filter_download(config),
            query_feedback=feedback,
            include_low_likelihood=True,
            include_audit_candidates=True,
        )
        if ranked.empty:
            print(f"\n[{idx}/{len(specs)}] dry-run {spec.keyword}: no remaining candidates")
            continue
        ranked = ranked.copy()
        ranked["dry_run_rank"] = range(1, len(ranked) + 1)
        out_path = report_dir / f"download_dry_run_{config.slug}.csv"
        display_cols = [
            "dry_run_rank",
            "download_decision_tier",
            "target_likelihood_score",
            "pre_download_evidence_type",
            "query_yield_prior",
            "video_id",
            "title",
            "search_query",
            "query_family",
            "target_likelihood_reason",
        ]
        cols = [col for col in display_cols if col in ranked.columns]
        ranked[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
        all_rows.append(ranked.assign(keyword=config.keyword, keyword_slug=config.slug))
        print(f"\n[{idx}/{len(specs)}] dry-run {spec.keyword} candidates={len(ranked)} -> {out_path}")
        print(ranked["download_decision_tier"].value_counts(dropna=False).to_string())
        print(ranked[cols].head(args.limit).to_string(index=False))
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True, sort=False)
        combined_path = report_dir / "download_dry_run_all.csv"
        combined.to_csv(combined_path, index=False, encoding="utf-8-sig")
        print(f"\nwrote combined dry-run report -> {combined_path}")


def run_hydrate_transcripts(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        print(f"\n[{idx}/{len(specs)}] hydrate transcripts {spec.keyword} ({spec.slug})")
        hydrate_transcripts(config, limit=args.limit, timeout=args.timeout)
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def run_hydrate_metadata(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        print(f"\n[{idx}/{len(specs)}] hydrate metadata {spec.keyword} ({spec.slug})")
        hydrate_metadata_rows(config, limit=args.limit, sleep_sec=args.sleep)
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def run_verify(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        current = status_for(config)
        if int(current["pending_verify"]) <= 0:
            print(f"\n[{idx}/{len(specs)}] skip verify {spec.keyword}: pending_verify=0")
            continue
        print(f"\n[{idx}/{len(specs)}] verify {spec.keyword} ({spec.slug}) pending={current['pending_verify']}")
        try:
            verify_cut(
                config=config,
                limit=args.limit,
                asr_model=args.asr_model,
                run_id=args.run_id or now_stamp(),
                delete_source_audio=not args.keep_source_audio,
                hydrate_metadata=args.hydrate_metadata,
            )
        except BaseException as exc:
            print(f"verify failed for {spec.keyword} ({spec.slug}): {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if args.stop_on_error:
                raise
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def collect_until_verify_args(args: argparse.Namespace) -> SimpleNamespace:
    values = vars(args).copy()
    values.update(
        {
            "limit": args.verify_limit,
            "keep_source_audio": args.keep_source_audio,
            "hydrate_metadata": args.hydrate_metadata,
            "stop_on_error": False,
        }
    )
    return SimpleNamespace(**values)


def run_verify_isolated(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    script = Path(__file__).resolve()
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=True)
        current = status_for(config)
        if int(current["pending_verify"]) <= 0:
            print(f"\n[{idx}/{len(specs)}] skip isolated verify {spec.keyword}: pending_verify=0")
            continue
        command = [
            sys.executable,
            "-u",
            str(script),
            "--keyword",
            spec.slug,
            "--base-dir",
            str(args.base_dir),
            "--namespace",
            args.namespace,
            "verify",
            "--limit",
            str(args.verify_limit),
            "--asr-model",
            args.asr_model,
            "--run-id",
            args.run_id or now_stamp(),
            "--sleep-between-keywords",
            "0",
        ]
        if args.keep_source_audio:
            command.append("--keep-source-audio")
        if args.hydrate_metadata:
            command.append("--hydrate-metadata")
        print(f"\n[{idx}/{len(specs)}] isolated verify {spec.keyword} ({spec.slug}) pending={current['pending_verify']}")
        result = subprocess.run(command, cwd=Path.cwd(), check=False)
        if result.returncode != 0:
            print(f"isolated verify failed for {spec.keyword} ({spec.slug}): exit_code={result.returncode}")
        if args.sleep_between_keywords > 0 and idx < len(specs):
            time.sleep(args.sleep_between_keywords)


def run_collect_until(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout_minutes * 60 if args.timeout_minutes > 0 else None
    round_no = 0
    idle_rounds = 0
    last_total = -1
    while True:
        round_no += 1
        print(f"\n=== collect round {round_no} ===")
        statuses = [status_for(config_for(spec, args, write=False)) for spec in specs]
        total = sum(int(row["accepted_rows"]) for row in statuses)
        print(f"accepted total={total} target_per_keyword={args.target_accepted}")
        under = [
            spec
            for spec, row in zip(specs, statuses)
            if int(row["accepted_rows"]) < args.target_accepted
        ]
        if not under:
            print("all selected keywords reached target")
            break
        if deadline is not None and time.monotonic() >= deadline:
            print("timeout reached before next collection action")
            break
        if args.max_rounds and round_no > args.max_rounds:
            print("max rounds reached")
            break

        pending_specs = [
            spec
            for spec, row in zip(specs, statuses)
            if int(row["pending_verify"]) > 0 and int(row["accepted_rows"]) < args.target_accepted
        ]
        if pending_specs:
            verify_args = collect_until_verify_args(args)
            run_verify_isolated(pending_specs, verify_args)
            statuses = [status_for(config_for(spec, args, write=False)) for spec in specs]
            total = sum(int(row["accepted_rows"]) for row in statuses)

        if total == last_total:
            idle_rounds += 1
        else:
            idle_rounds = 0
        last_total = total
        if args.max_idle_rounds and idle_rounds >= args.max_idle_rounds:
            print(f"stopping after {idle_rounds} idle rounds without accepted growth")
            break

        under = [
            spec
            for spec, row in zip(specs, statuses)
            if int(row["accepted_rows"]) < args.target_accepted
        ]
        if not under:
            print("all selected keywords reached target")
            break
        if deadline is not None and time.monotonic() >= deadline:
            print("timeout reached before download/discovery")
            break

        if args.discover_every_round and (round_no == 1 or round_no % args.discover_every_round == 0):
            for idx, spec in enumerate(under, 1):
                if deadline is not None and time.monotonic() >= deadline:
                    print("timeout reached during discovery")
                    break
                config = config_for(spec, args, write=True)
                queries = collect_queries(spec, args)
                print(f"\n[discover {idx}/{len(under)}] {spec.keyword} queries={len(queries)}")
                if args.discover_method in {"scrapling", "both"}:
                    discover_scrapling(
                        config=config,
                        queries=queries,
                        search_limit=args.discover_search_limit,
                        append=True,
                        timeout=args.timeout,
                        stealth=args.stealth,
                        sleep_between_queries=args.sleep_between_queries,
                    )
                if args.discover_method in {"yt-dlp", "both"}:
                    discover_ytdlp(
                        config=config,
                        queries=queries,
                        search_limit=args.discover_search_limit,
                        append=True,
                        sleep_between_queries=args.sleep_between_queries,
                    )
                if args.sleep_between_keywords > 0 and idx < len(under):
                    time.sleep(args.sleep_between_keywords)

        for idx, spec in enumerate(under, 1):
            if deadline is not None and time.monotonic() >= deadline:
                print("timeout reached during download")
                break
            config = config_for(spec, args, write=True)
            current = status_for(config)
            if int(current["accepted_rows"]) >= args.target_accepted:
                continue
            print(f"\n[download {idx}/{len(under)}] {spec.keyword} accepted={current['accepted_rows']}")
            download_queue(
                config=config,
                limit=args.download_limit,
                sleep_min=args.sleep_min,
                sleep_max=args.sleep_max,
                cooldown_hours_min=args.cooldown_hours_min,
                cooldown_hours_max=args.cooldown_hours_max,
                ignore_cooldown=args.ignore_cooldown,
                run_id=args.run_id or now_stamp(),
                selection_mode=args.selection_mode,
            )
            if args.sleep_between_keywords > 0 and idx < len(under):
                time.sleep(args.sleep_between_keywords)

        statuses = [status_for(config_for(spec, args, write=False)) for spec in specs]
        pending_specs = [
            spec
            for spec, row in zip(specs, statuses)
            if int(row["pending_verify"]) > 0 and int(row["accepted_rows"]) < args.target_accepted
        ]
        if pending_specs:
            verify_args = collect_until_verify_args(args)
            run_verify_isolated(pending_specs, verify_args)


def run_validate(specs: list[KeywordSpec], args: argparse.Namespace) -> None:
    for idx, spec in enumerate(specs, 1):
        config = config_for(spec, args, write=False)
        print(f"\n[{idx}/{len(specs)}] validate {spec.keyword} ({spec.slug})")
        validate(config, allow_empty_accepted=args.allow_empty_accepted)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch runner for independent Korean keyword YouTube collection.")
    parser.add_argument("--keyword", action="append", default=[], help="Keyword text or slug to run. Repeat to select a subset.")
    parser.add_argument("--keyword-config", default="", help="JSON keyword set. Object with 'keywords' list or a plain list.")
    parser.add_argument("--policy-profile", default="", help="Override keyword policy profile. Defaults to each keyword config.")
    parser.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    parser.add_argument("--namespace", default="v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("discover")
    p.add_argument("--method", choices=["scrapling", "yt-dlp"], default="scrapling")
    p.add_argument("--search-limit", type=int, default=80)
    p.add_argument("--query-strategy", choices=["manual", "rule", "adaptive"], default="manual")
    p.add_argument("--expand-queries", action="store_true")
    p.add_argument("--rescue-low-yield", action="store_true")
    p.add_argument("--embedding-model", default="")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--stealth", action="store_true")
    p.add_argument("--sleep-between-queries", type=float, default=1.0)
    p.add_argument("--sleep-between-keywords", type=float, default=2.0)

    p = sub.add_parser("download")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--target-accepted", type=int, default=220)
    p.add_argument("--sleep-min", type=float, default=20.0)
    p.add_argument("--sleep-max", type=float, default=45.0)
    p.add_argument("--sleep-between-keywords", type=float, default=5.0)
    p.add_argument("--cooldown-hours-min", type=float, default=8.0)
    p.add_argument("--cooldown-hours-max", type=float, default=12.0)
    p.add_argument("--ignore-cooldown", action="store_true")
    p.add_argument("--selection-mode", choices=["priority", "mixed", "adaptive_mixed", "random"], default="priority")
    p.add_argument("--run-id", default="")

    p = sub.add_parser("dry-run-download")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--selection-mode", choices=["priority", "mixed", "adaptive_mixed", "random"], default="adaptive_mixed")

    p = sub.add_parser("hydrate-transcripts")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--timeout", type=int, default=20)
    p.add_argument("--sleep-between-keywords", type=float, default=2.0)

    p = sub.add_parser("hydrate-metadata")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--sleep-between-keywords", type=float, default=2.0)

    p = sub.add_parser("verify")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--asr-model", default="small")
    p.add_argument("--run-id", default="")
    p.add_argument("--keep-source-audio", action="store_true")
    p.add_argument("--hydrate-metadata", action="store_true")
    p.add_argument("--sleep-between-keywords", type=float, default=1.0)
    p.add_argument("--stop-on-error", action="store_true")

    p = sub.add_parser("validate")
    p.add_argument("--allow-empty-accepted", action="store_true")
    sub.add_parser("report")

    p = sub.add_parser("collect-until")
    p.add_argument("--target-accepted", type=int, default=220)
    p.add_argument("--timeout-minutes", type=float, default=0.0)
    p.add_argument("--max-rounds", type=int, default=0)
    p.add_argument("--max-idle-rounds", type=int, default=3)
    p.add_argument("--download-limit", type=int, default=5)
    p.add_argument("--verify-limit", type=int, default=0)
    p.add_argument("--asr-model", default="small")
    p.add_argument("--discover-method", choices=["scrapling", "yt-dlp", "both"], default="scrapling")
    p.add_argument("--discover-search-limit", type=int, default=80)
    p.add_argument("--discover-every-round", type=int, default=1)
    p.add_argument("--query-strategy", choices=["manual", "rule", "adaptive"], default="adaptive")
    p.add_argument("--expand-queries", action="store_true")
    p.add_argument("--rescue-low-yield", action="store_true")
    p.add_argument("--embedding-model", default="")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--stealth", action="store_true")
    p.add_argument("--sleep-between-queries", type=float, default=1.0)
    p.add_argument("--sleep-min", type=float, default=20.0)
    p.add_argument("--sleep-max", type=float, default=45.0)
    p.add_argument("--sleep-between-keywords", type=float, default=5.0)
    p.add_argument("--cooldown-hours-min", type=float, default=8.0)
    p.add_argument("--cooldown-hours-max", type=float, default=12.0)
    p.add_argument("--ignore-cooldown", action="store_true")
    p.add_argument("--selection-mode", choices=["priority", "mixed", "adaptive_mixed", "random"], default="adaptive_mixed")
    p.add_argument("--keep-source-audio", action="store_true")
    p.add_argument("--hydrate-metadata", action="store_true")
    p.add_argument("--run-id", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    specs = selected_specs(args.keyword, args.keyword_config)
    if args.cmd == "discover":
        run_discover(specs, args)
    elif args.cmd == "download":
        run_download(specs, args)
    elif args.cmd == "dry-run-download":
        run_dry_run_download(specs, args)
    elif args.cmd == "hydrate-transcripts":
        run_hydrate_transcripts(specs, args)
    elif args.cmd == "hydrate-metadata":
        run_hydrate_metadata(specs, args)
    elif args.cmd == "verify":
        run_verify(specs, args)
    elif args.cmd == "validate":
        run_validate(specs, args)
    elif args.cmd == "report":
        report(specs, args)
    elif args.cmd == "collect-until":
        run_collect_until(specs, args)
    else:
        raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
