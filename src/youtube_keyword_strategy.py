from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_POLICY_PROFILE = "strict_default"


POLICY_PROFILES: dict[str, dict[str, object]] = {
    "strict_default": {
        "official_policy": "strict_pass_only",
        "uncertain_official_policy": "reject",
        "natural_speech_policy": "strict",
        "accept_subtitle_only": False,
    },
    "audit_uncertain_channel": {
        "official_policy": "audit_uncertain_channel",
        "uncertain_official_policy": "audit_only",
        "natural_speech_policy": "strict",
        "accept_subtitle_only": False,
    },
    "audit_official_like": {
        "official_policy": "audit_official_like",
        "uncertain_official_policy": "audit_only",
        "natural_speech_policy": "strict",
        "accept_subtitle_only": False,
    },
    "allow_personal_commentary": {
        "official_policy": "audit_uncertain_channel",
        "uncertain_official_policy": "audit_only",
        "natural_speech_policy": "strict",
        "accept_subtitle_only": False,
    },
    "low_yield_rescue": {
        "official_policy": "audit_uncertain_channel",
        "uncertain_official_policy": "audit_only",
        "natural_speech_policy": "strict",
        "accept_subtitle_only": False,
    },
}


@dataclass(frozen=True)
class StrategyKeywordSpec:
    keyword: str
    slug: str
    variants: tuple[str, ...] = ()
    manual_queries: tuple[str, ...] = ()
    policy_profile: str = DEFAULT_POLICY_PROFILE
    query_budget: int = 0
    rescue_enabled: bool = False


CONTEXT_BANK: tuple[dict[str, object], ...] = (
    {
        "context": "food",
        "anchors": "라면 음식 먹방 맛집 식당 카페 요리 레시피 메뉴 간식 배달 식사",
        "templates": ("{keyword} 먹방", "{keyword} 리뷰", "{keyword} 후기", "{keyword} 먹어봤어요", "{keyword} 끓여먹기"),
        "hidden": ("라면 먹방", "편의점 라면 리뷰", "야식 먹방", "컵라면 리뷰"),
    },
    {
        "context": "place_travel",
        "anchors": "여행 관광 산책 바다 해수욕장 역 맛집 카페 데이트 방문 갔다 브이로그",
        "templates": ("{keyword} 여행", "{keyword} 갔다", "{keyword} 브이로그", "{keyword} 맛집", "{keyword} 산책"),
        "hidden": ("여행 브이로그", "동네 산책", "맛집 갔다", "데이트 브이로그"),
    },
    {
        "context": "hospital_fee",
        "anchors": "병원 입원 퇴원 보험 비용 진료 수술 병원비 정산 영수증",
        "templates": ("{keyword} 얼마", "{keyword} 보험", "{keyword} 병원비", "{keyword} 나왔어요", "{keyword} 이야기"),
        "hidden": ("입원 브이로그", "퇴원 정산", "병원비 얼마", "보험 청구 후기", "입원 후기"),
    },
    {
        "context": "traffic_walk",
        "anchors": "도로 교통 횡단 보행 건너 사고 신호 길 운전 보도",
        "templates": ("{keyword} 건너", "{keyword} 사고", "{keyword} 앞", "{keyword}에서", "{keyword} 이야기"),
        "hidden": ("길 건너다가", "횡단보도 건너", "교통 사고 이야기", "보행자 사고"),
    },
    {
        "context": "housing",
        "anchors": "원룸 자취 이사 계약 월세 전세 부동산 방 구하기 집 투어",
        "templates": ("{keyword} 계약", "{keyword} 구하기", "{keyword} 투어", "{keyword} 이사", "{keyword} 브이로그"),
        "hidden": ("자취방 구하기", "월세 계약", "방 투어", "이사 브이로그"),
    },
    {
        "context": "family_event",
        "anchors": "상견례 결혼 부모님 예비 신랑 신부 가족 준비 식사",
        "templates": ("{keyword} 후기", "{keyword} 준비", "{keyword} 갔다", "{keyword} 브이로그", "{keyword} 이야기"),
        "hidden": ("결혼 준비 브이로그", "부모님 식사 자리", "예비부부 브이로그"),
    },
    {
        "context": "society_news_talk",
        "anchors": "논란 언론 공권력 사회 정치 사건 문제 보도 반응 이야기",
        "templates": ("{keyword} 이야기", "{keyword} 논란", "{keyword} 문제", "{keyword} 반응", "{keyword} 얘기"),
        "hidden": ("사회 이슈 이야기", "논란 정리", "뉴스 보고 생각", "사건 이야기"),
    },
    {
        "context": "study_lecture",
        "anchors": "공부 수업 강의 과제 시험 언어학 국어 한국어 음운론 설명",
        "templates": ("{keyword} 공부", "{keyword} 수업", "{keyword} 과제", "{keyword} 설명", "한국어 {keyword}"),
        "hidden": ("언어학 공부", "국어 문법 수업", "한국어 발음 공부", "학교 과제 브이로그"),
    },
    {
        "context": "history_memory",
        "anchors": "역사 사건 유적 박물관 평화공원 방문 기록 이야기",
        "templates": ("{keyword} 이야기", "{keyword} 사건", "{keyword} 방문", "{keyword} 역사", "{keyword} 갔다"),
        "hidden": ("역사 여행", "평화공원 방문", "사건 이야기", "박물관 브이로그"),
    },
    {
        "context": "leisure_play",
        "anchors": "물놀이 수영 워터파크 계곡 해수욕장 바다 풀장 여름 휴가 놀러",
        "templates": ("{keyword} 갔다", "{keyword} 브이로그", "{keyword} 여행", "{keyword} 준비물", "{keyword} 후기"),
        "hidden": ("워터파크 브이로그", "계곡 놀러", "해수욕장 물놀이", "수영장 브이로그"),
    },
    {
        "context": "reaction_colloquial",
        "anchors": "난리 난리난 난리남 난리났다 반응 화제 댓글 이야기 상황",
        "templates": ("{keyword}났어요", "{keyword}났다", "{keyword}난", "{keyword}남", "{keyword} 반응"),
        "hidden": ("반응 난리", "댓글 반응", "요즘 화제", "상황 이야기"),
    },
    {
        "context": "production_business",
        "anchors": "생산량 공장 제조 물량 공급 수출 생산 라인 업체 산업 통계",
        "templates": ("{keyword} 늘었다", "{keyword} 줄었다", "{keyword} 통계", "{keyword} 공장", "{keyword} 이야기"),
        "hidden": ("공장 브이로그", "생산 현장", "제조업 이야기", "수출 물량"),
    },
    {
        "context": "online_life",
        "anchors": "온라인 인터넷 수업 쇼핑 주문 강의 회의 게임 비대면 서비스",
        "templates": ("{keyword} 수업", "{keyword} 쇼핑", "{keyword} 주문", "{keyword} 강의", "{keyword}으로"),
        "hidden": ("온라인 수업 브이로그", "인터넷 쇼핑 후기", "비대면 수업", "온라인 주문"),
    },
    {
        "context": "object_tool",
        "anchors": "칼날 칼 면도기 커터날 교체 도구 주방 조리 손질 날카로운",
        "templates": ("{keyword} 교체", "{keyword} 리뷰", "{keyword} 관리", "{keyword} 조심", "{keyword} 후기"),
        "hidden": ("면도기 날 교체", "커터칼 교체", "주방칼 관리", "칼 손질"),
    },
    {
        "context": "daily_general",
        "anchors": "일상 브이로그 후기 이야기 얘기 썰 궁금 준비 경험 고민",
        "templates": ("{keyword} 이야기", "{keyword} 얘기", "{keyword} 후기", "{keyword} 때문에", "{keyword} 궁금해서"),
        "hidden": ("일상 브이로그", "요즘 이야기", "경험담", "고민 상담"),
    },
)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def unique_values(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        text = clean_text(value)
        if text and text not in out:
            out.append(text)
    return out


def slugify_keyword(keyword: str) -> str:
    asciiish = re.sub(r"[^A-Za-z0-9_.-]+", "_", keyword).strip("_").lower()
    if asciiish:
        return asciiish[:48]
    return f"keyword_{hashlib.md5(keyword.encode('utf-8')).hexdigest()[:10]}"


def norm_hangul(value: object) -> str:
    return "".join(ch for ch in clean_text(value) if "\uac00" <= ch <= "\ud7a3")


def has_final_coda(text: str) -> bool:
    hangul = norm_hangul(text)
    if not hangul:
        return False
    code = ord(hangul[-1])
    if not (0xAC00 <= code <= 0xD7A3):
        return False
    return (code - 0xAC00) % 28 != 0


def particle_queries(keyword: str) -> list[str]:
    if has_final_coda(keyword):
        particles = ("이", "은", "을", "에", "에서", "으로")
    else:
        particles = ("가", "는", "를", "에", "에서", "로")
    return [f"{keyword}{particle}" for particle in particles]


def policy_values(profile: str) -> dict[str, object]:
    return dict(POLICY_PROFILES.get(profile, POLICY_PROFILES[DEFAULT_POLICY_PROFILE]))


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_keyword_specs(path: Path) -> list[StrategyKeywordSpec]:
    data = _load_json(path)
    rows = data.get("keywords", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("keyword config must be a list or an object with a 'keywords' list")
    specs: list[StrategyKeywordSpec] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each keyword config row must be an object")
        keyword = clean_text(row.get("keyword"))
        if not keyword:
            raise ValueError("keyword config row is missing 'keyword'")
        variants = unique_values([clean_text(item) for item in row.get("variants", []) if clean_text(item)])
        manual_queries = unique_values([clean_text(item) for item in row.get("manual_queries", row.get("queries", [])) if clean_text(item)])
        specs.append(
            StrategyKeywordSpec(
                keyword=keyword,
                slug=clean_text(row.get("slug")) or slugify_keyword(keyword),
                variants=tuple(variants),
                manual_queries=tuple(manual_queries),
                policy_profile=clean_text(row.get("policy_profile")) or DEFAULT_POLICY_PROFILE,
                query_budget=int(row.get("query_budget") or 0),
                rescue_enabled=bool(row.get("rescue_enabled", False)),
            )
        )
    return specs


class OptionalEmbeddingRanker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        if model_name:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                self.model = None

    @property
    def available(self) -> bool:
        return self.model is not None

    def scores(self, query: str, candidates: list[str]) -> list[float]:
        if self.model is None or not candidates:
            return [0.0 for _ in candidates]
        vectors = self.model.encode([query, *candidates], normalize_embeddings=True)
        base = np.asarray(vectors[0], dtype=np.float32)
        rest = np.asarray(vectors[1:], dtype=np.float32)
        return [float(np.dot(base, item)) for item in rest]


def local_tfidf_scores(query: str, candidates: list[str]) -> tuple[list[float], bool]:
    if not candidates:
        return [], False
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception:
        return [0.0 for _ in candidates], False
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform([query, *candidates])
    scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    return [float(score) for score in scores], True


def heuristic_context_score(keyword: str, variants: Iterable[str], context: dict[str, object]) -> float:
    text = norm_hangul(" ".join([keyword, *variants]))
    anchors = [norm_hangul(token) for token in clean_text(context.get("anchors")).split()]
    context_name = clean_text(context.get("context"))
    score = 0.0
    context_hints = (
        ("입원", "hospital_fee", 6.0),
        ("병원비", "hospital_fee", 6.0),
        ("횡단", "traffic_walk", 6.0),
        ("보행", "traffic_walk", 4.5),
        ("상견례", "family_event", 6.0),
        ("음운", "study_lecture", 6.0),
        ("언어학", "study_lecture", 5.0),
        ("노근리", "history_memory", 6.0),
        ("사건", "history_memory", 4.0),
        ("물놀이", "leisure_play", 6.0),
        ("수영", "leisure_play", 5.0),
        ("워터파크", "leisure_play", 5.0),
        ("난리", "reaction_colloquial", 6.0),
        ("생산", "production_business", 6.0),
        ("공장", "production_business", 4.5),
        ("온라인", "online_life", 6.0),
        ("인터넷", "online_life", 4.5),
        ("칼날", "object_tool", 6.0),
        ("커터", "object_tool", 4.5),
    )
    for needle, hinted_context, boost in context_hints:
        if needle in text and context_name == hinted_context:
            score += boost
    for anchor in anchors:
        if not anchor:
            continue
        if anchor in text or text in anchor:
            score += 3.0
        elif len(anchor) >= 2 and any(anchor[index : index + 2] in text for index in range(0, len(anchor) - 1)):
            score += 0.35
    if context_name == "history_memory" and "사건" in text and not any(token in text for token in ["논란", "언론", "공권력", "정치", "보도"]):
        score += 2.0
    return score


def ranked_contexts(keyword: str, variants: Iterable[str], embedding_model: str = "") -> tuple[list[tuple[dict[str, object], float]], str]:
    contexts = list(CONTEXT_BANK)
    ranker = OptionalEmbeddingRanker(embedding_model)
    anchors = [clean_text(ctx.get("anchors")) for ctx in contexts]
    query_text = " ".join(unique_values([keyword, *variants]))
    if ranker.available:
        generator = "template_bank_embedding"
        model_scores = ranker.scores(query_text, anchors)
    else:
        model_scores, has_tfidf = local_tfidf_scores(query_text, anchors)
        generator = "template_bank_tfidf" if has_tfidf else "template_bank_heuristic"
    rows: list[tuple[dict[str, object], float]] = []
    for context, model_score in zip(contexts, model_scores):
        score = heuristic_context_score(keyword, variants, context) + float(model_score) * 5.0
        rows.append((context, score))
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows, generator


def _query_record(
    query: str,
    family: str,
    generator: str,
    rank: float,
    budget: float,
    requires_keyword_in_title: bool,
    semantic_context: str = "",
    profile: str = DEFAULT_POLICY_PROFILE,
) -> dict[str, object]:
    policy = policy_values(profile)
    return {
        "query": query,
        "query_family": family,
        "query_generator": generator,
        "query_rank_score": round(float(rank), 6),
        "budget_weight": round(float(budget), 6),
        "requires_keyword_in_title": "true" if requires_keyword_in_title else "false",
        "semantic_context": semantic_context,
        "policy_profile": profile,
        "official_policy": policy["official_policy"],
        "uncertain_official_policy": policy["uncertain_official_policy"],
        "natural_speech_policy": policy["natural_speech_policy"],
        "accept_subtitle_only": "true" if policy["accept_subtitle_only"] else "false",
        "natural_speech_likelihood": "",
        "keyword_context_likelihood": "",
        "official_like_risk": "",
    }


KEYWORD_SPECIFIC_QUERIES: dict[str, tuple[tuple[str, str, bool, str, float], ...]] = {
    "hospitalization_fee": (
        ("기본진료료 입원료", "semantic_context", True, "hospital_fee", 120.0),
        ("입원료 체감제", "semantic_context", True, "hospital_fee", 119.5),
        ("입원료체감제", "semantic_context", True, "hospital_fee", 119.0),
        ("입원료 차등제", "semantic_context", True, "hospital_fee", 118.8),
        ("입원료 수가", "semantic_context", True, "hospital_fee", 118.7),
        ("요양병원 입원료", "semantic_context", True, "hospital_fee", 118.6),
        ("입원료 계산", "semantic_context", True, "hospital_fee", 118.5),
        ("입원료 청구", "semantic_context", True, "hospital_fee", 118.0),
        ("입원료 산정", "semantic_context", True, "hospital_fee", 117.5),
        ("상급병실 입원료", "semantic_context", True, "hospital_fee", 117.0),
        ("상급종합병원 입원료", "semantic_context", True, "hospital_fee", 116.8),
        ("의료급여 입원료", "semantic_context", True, "hospital_fee", 116.7),
        ("입원료 병원비", "semantic_context", True, "hospital_fee", 116.5),
        ("입원료 보험", "semantic_context", True, "hospital_fee", 116.0),
        ("입원비 입원료", "semantic_context", True, "hospital_fee", 115.5),
        ("병원비 입원료", "semantic_context", True, "hospital_fee", 115.0),
        ("퇴원 정산 입원료", "semantic_context", True, "hospital_fee", 114.5),
        ("입원 브이로그 병원비", "title_hidden_rescue", False, "hospital_fee", 57.0),
        ("퇴원 정산", "title_hidden_rescue", False, "hospital_fee", 56.5),
        ("병원비 정산", "title_hidden_rescue", False, "hospital_fee", 56.0),
    ),
    "crosswalk_road": (
        ("\"횡단로\"", "literal", True, "traffic_walk", 121.0),
        ("횡단로 발음", "semantic_context", True, "pronunciation_lecture", 124.0),
        ("횡단로 횡단노", "semantic_context", True, "pronunciation_lecture", 123.5),
        ("횡단노 발음", "semantic_context", True, "pronunciation_lecture", 123.48),
        ("횡단노 비음화", "semantic_context", True, "pronunciation_lecture", 123.47),
        ("횡단노 유음화", "semantic_context", True, "pronunciation_lecture", 123.46),
        ("횡단노 음운", "semantic_context", True, "pronunciation_lecture", 123.455),
        ("횡단노라고", "semantic_context", True, "pronunciation_lecture", 123.452),
        ("횡단노는", "semantic_context", True, "pronunciation_lecture", 123.451),
        ("횡단노를", "semantic_context", True, "pronunciation_lecture", 123.45),
        ("횡단로[횡단노]", "semantic_context", True, "pronunciation_lecture", 123.45),
        ("Korean pronunciation 횡단로", "semantic_context", True, "pronunciation_lecture", 123.44),
        ("Korean lateralization 횡단로", "semantic_context", True, "pronunciation_lecture", 123.43),
        ("Korean ㄴㄹ 횡단로", "semantic_context", True, "pronunciation_lecture", 123.42),
        ("한국어 발음 횡단로", "semantic_context", True, "pronunciation_lecture", 123.41),
        ("한국어 ㄴㄹ 발음 횡단로", "semantic_context", True, "pronunciation_lecture", 123.405),
        ("횡단로 횡단노 국어", "semantic_context", True, "pronunciation_lecture", 123.4),
        ("\"횡단노\"", "literal", True, "pronunciation_lecture", 123.395),
        ("\"횡단로\" \"발음\"", "semantic_context", True, "pronunciation_lecture", 123.392),
        ("\"횡단로\" \"횡단노\"", "semantic_context", True, "pronunciation_lecture", 123.39),
        ("횡단로 발음 예시", "semantic_context", True, "pronunciation_lecture", 123.388),
        ("횡단노 발음 예시", "semantic_context", True, "pronunciation_lecture", 123.386),
        ("비음화 예시 횡단로", "semantic_context", True, "pronunciation_lecture", 123.384),
        ("음운 변동 횡단로", "semantic_context", True, "pronunciation_lecture", 123.382),
        ("표준 발음법 횡단로", "semantic_context", True, "pronunciation_lecture", 123.38),
        ("한국어 발음 횡단노", "semantic_context", True, "pronunciation_lecture", 123.378),
        ("국어 문법 횡단로", "semantic_context", True, "pronunciation_lecture", 123.376),
        ("ㄴㄹ 비음화 예시", "semantic_context", True, "pronunciation_lecture", 123.374),
        ("ㄹ의 비음화 예시", "semantic_context", True, "pronunciation_lecture", 123.372),
        ("횡단로 횡단노 입원료", "semantic_context", True, "pronunciation_lecture", 123.35),
        ("공권력 상견례 횡단로", "semantic_context", True, "pronunciation_lecture", 123.3),
        ("동원령 상견례 횡단로", "semantic_context", True, "pronunciation_lecture", 123.25),
        ("ㄹ의 비음화 횡단로", "semantic_context", True, "pronunciation_lecture", 123.2),
        ("유음의 비음화 횡단로", "semantic_context", True, "pronunciation_lecture", 123.15),
        ("횡단로 음운", "semantic_context", True, "pronunciation_lecture", 123.0),
        ("횡단로 국어", "semantic_context", True, "pronunciation_lecture", 122.5),
        ("횡단로 입원료 상견례", "semantic_context", True, "pronunciation_lecture", 122.0),
        ("ㄴㄹ 발음 횡단로", "semantic_context", True, "pronunciation_lecture", 121.8),
        ("유음화 비음화 횡단로", "semantic_context", True, "pronunciation_lecture", 121.6),
        ("사각지대 횡단로", "semantic_context", True, "driving_instruction", 121.4),
        ("운전 횡단로", "semantic_context", True, "driving_instruction", 121.2),
        ("lyun 횡단로", "semantic_context", True, "driving_instruction", 121.15),
        ("운전포인트 횡단로", "semantic_context", True, "driving_instruction", 121.12),
        ("횡단로를 그려놓은데요", "semantic_context", True, "driving_instruction", 121.1),
        ("횡단로 보행자 싸인 lyun", "semantic_context", True, "driving_instruction", 121.05),
        ("횡단로를", "particle", True, "driving_instruction", 121.0),
        ("횡단로를 그려", "semantic_context", True, "driving_instruction", 120.9),
        ("횡단로 보행자 싸인", "semantic_context", True, "driving_instruction", 120.8),
        ("횡단로 신호", "semantic_context", True, "driving_instruction", 120.75),
        ("횡단로 신호등", "semantic_context", True, "driving_instruction", 120.7),
        ("횡단로 정지선", "semantic_context", True, "driving_instruction", 120.65),
        ("무신호 횡단로", "semantic_context", True, "driving_instruction", 120.6),
        ("횡단로 조심", "semantic_context", True, "driving_instruction", 120.55),
        ("횡단로가 있습니다", "semantic_context", True, "driving_instruction", 120.5),
        ("횡단로가 들어올", "semantic_context", True, "driving_instruction", 120.45),
        ("횡단로는 사람이", "semantic_context", True, "driving_instruction", 120.4),
        ("횡단로에만", "semantic_context", True, "driving_instruction", 120.35),
        ("횡단로와 과속방지턱", "semantic_context", True, "driving_instruction", 120.3),
        ("고원식 횡단로", "semantic_context", True, "driving_instruction", 120.25),
        ("횡단로 과속방지턱", "semantic_context", True, "driving_instruction", 120.2),
        ("횡단로 걸칠", "semantic_context", True, "driving_instruction", 120.15),
        ("횡단로 사람이", "semantic_context", True, "driving_instruction", 120.1),
        ("횡단로를 넘자마자", "semantic_context", True, "driving_instruction", 120.09),
        ("횡단로 시장", "semantic_context", True, "driving_instruction", 120.085),
        ("횡단로 가서", "semantic_context", True, "driving_instruction", 120.08),
        ("횡단로 신호가", "semantic_context", True, "driving_instruction", 120.075),
        ("횡단로는 사람이 건널", "semantic_context", True, "driving_instruction", 120.07),
        ("건넘길 횡단로", "semantic_context", True, "driving_instruction", 120.065),
        ("횡단로 이래 가지고", "semantic_context", True, "driving_instruction", 120.06),
        ("횡단로 보행 신호", "semantic_context", True, "driving_instruction", 120.055),
        ("횡단로 통과", "semantic_context", True, "driving_instruction", 120.05),
        ("횡단로 진입", "semantic_context", True, "driving_instruction", 120.045),
        ("횡단로 좌회전", "semantic_context", True, "driving_instruction", 120.04),
        ("횡단로 우회전", "semantic_context", True, "driving_instruction", 120.035),
        ("횡단로 꼬리물기", "semantic_context", True, "driving_instruction", 120.03),
        ("횡단로 앞 정지", "semantic_context", True, "driving_instruction", 120.025),
        ("횡단로 정지", "semantic_context", True, "driving_instruction", 120.02),
        ("횡단로 뜻", "semantic_context", True, "traffic_walk", 120.0),
        ("횡단로 설치", "semantic_context", True, "traffic_walk", 119.5),
        ("도로 횡단로", "semantic_context", True, "traffic_walk", 119.0),
        ("보행자 횡단로", "semantic_context", True, "traffic_walk", 118.8),
        ("보행 횡단로", "semantic_context", True, "traffic_walk", 118.5),
        ("횡단로 사고", "semantic_context", True, "traffic_walk", 118.0),
        ("횡단로 보행자", "semantic_context", True, "traffic_walk", 117.5),
        ("횡단로 건너", "semantic_context", True, "traffic_walk", 117.0),
        ("횡단로 앞에서", "semantic_context", True, "traffic_walk", 116.5),
        ("횡단로 이야기", "semantic_context", True, "traffic_walk", 116.0),
        ("횡단보도 횡단로", "semantic_context", True, "traffic_walk", 115.5),
        ("무단횡단 횡단로", "semantic_context", True, "traffic_walk", 115.0),
        ("보행자 사고", "title_hidden_rescue", False, "traffic_walk", 55.0),
        ("횡단보도 건너다가", "title_hidden_rescue", False, "traffic_walk", 54.5),
    ),
    "phonology": (
        ("한국어 음운론", "semantic_context", True, "study_lecture", 122.0),
        ("국어 음운론", "semantic_context", True, "study_lecture", 121.5),
        ("중세 국어 음운론", "semantic_context", True, "study_lecture", 121.0),
        ("음운론이란", "semantic_context", True, "study_lecture", 120.9),
        ("음운론은", "semantic_context", True, "study_lecture", 120.8),
        ("음운론 개론", "semantic_context", True, "study_lecture", 120.5),
        ("음운론 강의", "semantic_context", True, "study_lecture", 120.0),
        ("음운론 개념", "semantic_context", True, "study_lecture", 119.5),
        ("음운론 설명", "semantic_context", True, "study_lecture", 119.0),
        ("음운론 공부", "semantic_context", True, "study_lecture", 118.0),
        ("음운론 수업", "semantic_context", True, "study_lecture", 117.5),
        ("음운론 과제", "semantic_context", True, "study_lecture", 117.0),
        ("음운론 시험", "semantic_context", True, "study_lecture", 116.5),
        ("음운론 어렵다", "semantic_context", True, "study_lecture", 116.0),
        ("언어학과 음운론", "semantic_context", True, "study_lecture", 115.0),
        ("언어학 공부", "title_hidden_rescue", False, "study_lecture", 55.0),
        ("국어 문법 공부", "title_hidden_rescue", False, "study_lecture", 54.5),
    ),
    "water_play": (
        ("물놀이하러", "semantic_context", True, "leisure_play", 118.0),
        ("물놀이하고", "semantic_context", True, "leisure_play", 117.5),
        ("계곡 물놀이", "semantic_context", True, "leisure_play", 117.0),
        ("워터파크 물놀이", "semantic_context", True, "leisure_play", 116.5),
        ("수영장 물놀이", "semantic_context", True, "leisure_play", 116.0),
        ("물놀이 브이로그", "semantic_context", True, "leisure_play", 115.5),
        ("계곡 놀러", "title_hidden_rescue", False, "leisure_play", 55.0),
        ("워터파크 브이로그", "title_hidden_rescue", False, "leisure_play", 54.5),
    ),
    "uproar": (
        ("\"난리\"", "literal", True, "reaction_colloquial", 121.0),
        ("난리 후기", "speech_template", True, "reaction_colloquial", 120.5),
        ("난리 이야기", "speech_template", True, "reaction_colloquial", 120.0),
        ("난리났다", "semantic_context", True, "reaction_colloquial", 118.0),
        ("난리났어요", "semantic_context", True, "reaction_colloquial", 117.5),
        ("난리난 브이로그", "semantic_context", True, "reaction_colloquial", 117.0),
        ("난리남", "semantic_context", True, "reaction_colloquial", 116.5),
        ("난리 반응", "semantic_context", True, "reaction_colloquial", 116.0),
        ("요즘 난리난", "semantic_context", True, "reaction_colloquial", 115.5),
        ("완전 난리", "semantic_context", True, "reaction_colloquial", 115.0),
        ("반응 난리", "title_hidden_rescue", False, "reaction_colloquial", 55.0),
    ),
}


def keyword_specific_query_rows(spec: StrategyKeywordSpec) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, (query, family, requires_keyword, context, rank) in enumerate(KEYWORD_SPECIFIC_QUERIES.get(spec.slug, ())):
        rows.append(
            _query_record(
                query,
                family,
                "keyword_specific",
                rank - index * 0.1,
                1.25 if requires_keyword else 0.55,
                requires_keyword,
                context,
                spec.policy_profile,
            )
        )
    return rows


def generate_query_table(
    spec: StrategyKeywordSpec,
    strategy: str = "adaptive",
    rescue_low_yield: bool = False,
    embedding_model: str = "",
) -> pd.DataFrame:
    if strategy == "manual":
        rows = [
            _query_record(query, "manual", "manual_config", 100.0 - index, 1.0, True, profile=spec.policy_profile)
            for index, query in enumerate(unique_values(spec.manual_queries or (spec.keyword,)))
        ]
        return pd.DataFrame(rows)

    rows: list[dict[str, object]] = []
    for index, query in enumerate(unique_values(spec.manual_queries)):
        rows.append(_query_record(query, "manual", "manual_config", 120.0 - index, 1.2, True, profile=spec.policy_profile))
    rows.extend(keyword_specific_query_rows(spec))

    literal_queries = [spec.keyword, f'"{spec.keyword}"']
    for variant in spec.variants:
        literal_queries.extend([variant, f'"{variant}"'])
    for index, query in enumerate(unique_values(literal_queries)):
        rows.append(_query_record(query, "literal", "rule_literal", 95.0 - index * 0.5, 1.0, True, profile=spec.policy_profile))

    for index, query in enumerate(unique_values(particle_queries(spec.keyword))):
        rows.append(_query_record(query, "particle", "rule_particle", 88.0 - index * 0.3, 0.8, True, profile=spec.policy_profile))

    speech_templates = (
        "{keyword} 이야기",
        "{keyword} 얘기",
        "{keyword} 후기",
        "{keyword} 리뷰",
        "{keyword} 일상",
        "{keyword} 브이로그",
        "{keyword} 때문에",
        "{keyword} 했는데",
        "{keyword} 궁금해서",
        "{keyword} 썰",
    )
    for index, template in enumerate(speech_templates):
        rows.append(_query_record(template.format(keyword=spec.keyword), "speech_template", "rule_speech_template", 82.0 - index * 0.4, 0.9, True, profile=spec.policy_profile))

    if strategy == "adaptive":
        contexts, generator = ranked_contexts(spec.keyword, [*spec.variants, *spec.manual_queries], embedding_model=embedding_model)
        max_score = float(contexts[0][1]) if contexts else 0.0
        selected = [
            item
            for item in contexts
            if item[1] > 0
            and item[1] >= 1.0
            and (max_score <= 3.0 or item[1] >= max_score * 0.35)
        ][:3]
        if not selected:
            daily = next((item for item in contexts if clean_text(item[0].get("context")) == "daily_general"), None)
            selected = [daily] if daily is not None else contexts[:1]
        if not any(clean_text(item[0].get("context")) == "daily_general" for item in selected):
            daily = next((item for item in contexts if clean_text(item[0].get("context")) == "daily_general"), None)
            if daily is not None:
                selected.append(daily)
        for context_index, (context, score) in enumerate(selected):
            name = clean_text(context.get("context"))
            for template_index, template in enumerate(context.get("templates", ())):
                rank = 76.0 + max(0.0, score) * 2.0 - context_index * 3.0 - template_index * 0.25
                rows.append(_query_record(clean_text(template).format(keyword=spec.keyword), "semantic_context", generator, rank, 1.0 + max(0.0, score) / 10.0, True, name, spec.policy_profile))
        if rescue_low_yield or spec.rescue_enabled:
            hidden_contexts = [
                (context, score)
                for context, score in selected
                if clean_text(context.get("context")) != "daily_general" and score >= 1.0
            ]
            for context_index, (context, score) in enumerate(hidden_contexts):
                name = clean_text(context.get("context"))
                for template_index, template in enumerate(context.get("hidden", ())):
                    rank = 58.0 + max(0.0, score) * 1.5 - context_index * 3.5 - template_index * 0.3
                    rows.append(_query_record(clean_text(template), "title_hidden_rescue", generator, rank, 0.5 + max(0.0, score) / 20.0, False, name, spec.policy_profile))

    deduped: dict[str, dict[str, object]] = {}
    for row in rows:
        query = clean_text(row.get("query"))
        if not query:
            continue
        current = deduped.get(query)
        if current is None or float(row["query_rank_score"]) > float(current["query_rank_score"]):
            deduped[query] = row
    out = pd.DataFrame(deduped.values())
    if out.empty:
        return pd.DataFrame(columns=["query", "query_family", "query_generator", "query_rank_score", "budget_weight", "requires_keyword_in_title"])
    out = out.sort_values(["query_rank_score", "query"], ascending=[False, True]).reset_index(drop=True)
    if spec.query_budget and spec.query_budget > 0:
        out = apply_query_budget(out, spec.query_budget)
    return out.reset_index(drop=True)


def apply_query_budget(rows: pd.DataFrame, budget: int) -> pd.DataFrame:
    if budget <= 0 or len(rows) <= budget:
        return rows.reset_index(drop=True)
    selected: list[pd.DataFrame] = []
    used: set[int] = set()

    manual = rows[rows["query_family"].eq("manual")].head(budget)
    if not manual.empty:
        selected.append(manual)
        used.update(manual.index.tolist())
    remaining_slots = max(0, budget - sum(len(frame) for frame in selected))
    family_order = ["literal", "speech_template", "semantic_context", "title_hidden_rescue", "particle"]
    for family in family_order:
        if remaining_slots <= 0:
            break
        family_rows = rows[(rows["query_family"].eq(family)) & (~rows.index.isin(used))].head(1)
        if family_rows.empty:
            continue
        selected.append(family_rows)
        used.update(family_rows.index.tolist())
        remaining_slots -= len(family_rows)

    current_count = sum(len(frame) for frame in selected)
    if current_count < budget:
        fill = rows[~rows.index.isin(used)].head(budget - current_count)
        if not fill.empty:
            selected.append(fill)
    if not selected:
        return rows.head(budget).reset_index(drop=True)
    return pd.concat(selected, ignore_index=False, sort=False).sort_values(["query_rank_score", "query"], ascending=[False, True]).head(budget).reset_index(drop=True)


def query_rows_to_records(query_rows: pd.DataFrame) -> list[dict[str, object]]:
    if query_rows.empty:
        return []
    out = query_rows.copy()
    out["query_rank_score"] = pd.to_numeric(out.get("query_rank_score", 0.0), errors="coerce").fillna(0.0)
    out["budget_weight"] = pd.to_numeric(out.get("budget_weight", 1.0), errors="coerce").fillna(1.0)
    return out.to_dict("records")
