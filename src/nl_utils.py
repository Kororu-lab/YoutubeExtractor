from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


SBASE = 0xAC00
S_END = 0xD7A3
VCOUNT = 21
TCOUNT = 28
NCOUNT = VCOUNT * TCOUNT

ONSETS = [
    "ㄱ",
    "ㄲ",
    "ㄴ",
    "ㄷ",
    "ㄸ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅃ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅉ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
]
NUCLEI = [
    "ㅏ",
    "ㅐ",
    "ㅑ",
    "ㅒ",
    "ㅓ",
    "ㅔ",
    "ㅕ",
    "ㅖ",
    "ㅗ",
    "ㅘ",
    "ㅙ",
    "ㅚ",
    "ㅛ",
    "ㅜ",
    "ㅝ",
    "ㅞ",
    "ㅟ",
    "ㅠ",
    "ㅡ",
    "ㅢ",
    "ㅣ",
]
CODAS = [
    "",
    "ㄱ",
    "ㄲ",
    "ㄳ",
    "ㄴ",
    "ㄵ",
    "ㄶ",
    "ㄷ",
    "ㄹ",
    "ㄺ",
    "ㄻ",
    "ㄼ",
    "ㄽ",
    "ㄾ",
    "ㄿ",
    "ㅀ",
    "ㅁ",
    "ㅂ",
    "ㅄ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
]

ONSET_N = "ㄴ"
ONSET_L = "ㄹ"
ONSET_IEUNG = "ㅇ"
CODA_N = "ㄴ"
CODA_L = "ㄹ"
CODA_NONE = ""
SIMPLE_CODAS = {
    "ㄱ",
    "ㄲ",
    "ㄴ",
    "ㄷ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
}
COMPLEX_CODAS = set(CODAS) - SIMPLE_CODAS - {CODA_NONE}
TRAIN_CONTROL_CONDITIONS = {
    "CODA_N_SINGLE_INTERNAL_CVCCV",
    "CODA_L_SINGLE_INTERNAL_CVCCV",
    "ONSET_N_SINGLE_INTERNAL_CVCCV",
    "ONSET_L_SINGLE_INTERNAL_CVCCV",
}

TEXT_ENCODINGS = ("cp949", "euc-kr", "utf-8-sig", "utf-8")
TRN_ENCODINGS = ("utf-8-sig", "utf-8", "cp949", "euc-kr")

NOISE_RE = re.compile(r"\b[bnol]/|잡음|noise", re.IGNORECASE)
LAUGHTER_RE = re.compile(r"웃음|laugh", re.IGNORECASE)
DISFLUENCY_RE = re.compile(r"[+*]|/\s|[가-힣]/")
HANGUL_OR_SPACE_RE = re.compile(r"[^가-힣\s]+")
SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Syllable:
    char: str
    onset: str
    nucleus: str
    coda: str
    char_index: int
    eojeol_index: int
    syllable_index_in_eojeol: int
    eojeol_length: int
    num_eojeols: int

    @property
    def is_eojeol_initial(self) -> bool:
        return self.syllable_index_in_eojeol == 0

    @property
    def is_eojeol_final(self) -> bool:
        return self.syllable_index_in_eojeol == self.eojeol_length - 1

    @property
    def is_utterance_initial(self) -> bool:
        return self.eojeol_index == 0 and self.is_eojeol_initial

    @property
    def is_utterance_final(self) -> bool:
        return self.eojeol_index == self.num_eojeols - 1 and self.is_eojeol_final


def is_hangul_syllable(ch: str) -> bool:
    if len(ch) != 1:
        return False
    code = ord(ch)
    return SBASE <= code <= S_END


def decompose_syllable(ch: str) -> tuple[str, str, str]:
    if not is_hangul_syllable(ch):
        raise ValueError(f"Not a precomposed Hangul syllable: {ch!r}")
    offset = ord(ch) - SBASE
    onset = ONSETS[offset // NCOUNT]
    nucleus = NUCLEI[(offset % NCOUNT) // TCOUNT]
    coda = CODAS[offset % TCOUNT]
    return onset, nucleus, coda


def decode_bytes(data: bytes, encodings: Iterable[str]) -> tuple[str, str]:
    for encoding in encodings:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def read_text_file(path: Path, encodings: Iterable[str] = TEXT_ENCODINGS) -> tuple[str, str]:
    return decode_bytes(path.read_bytes(), encodings)


def parse_trn_line(line: str) -> tuple[str, str]:
    if " :: " not in line:
        return "", line.strip()
    rel_path, transcript = line.split(" :: ", 1)
    return rel_path.strip().replace("\\", "/"), transcript.strip()


def load_trn_rows(script_root: Path) -> dict[str, dict[str, str]]:
    split_files = {
        "train": "train.trn",
        "dev": "dev.trn",
        "eval_clean": "eval_clean.trn",
        "eval_other": "eval_other.trn",
    }
    rows: dict[str, dict[str, str]] = {}
    for split, filename in split_files.items():
        path = script_root / filename
        if not path.exists():
            continue
        text, encoding = read_text_file(path, TRN_ENCODINGS)
        for line_no, line in enumerate(text.splitlines(), 1):
            rel_path, transcript = parse_trn_line(line)
            if not rel_path:
                continue
            rows[rel_path] = {
                "split": split,
                "trn_source": filename,
                "trn_line_no": str(line_no),
                "transcript_trn": transcript,
                "trn_encoding": encoding,
            }
    return rows


def utterance_id_from_path(path: Path | str) -> str:
    return Path(str(path)).stem


def normalize_transcript(raw: str) -> dict[str, object]:
    raw = "" if raw is None else str(raw)
    nfc = unicodedata.normalize("NFC", raw)
    transcript_search = HANGUL_OR_SPACE_RE.sub(" ", nfc)
    transcript_search = SPACE_RE.sub(" ", transcript_search).strip()
    has_noise_tag = bool(NOISE_RE.search(nfc))
    has_laughter_tag = bool(LAUGHTER_RE.search(nfc))
    has_disfluency = bool(DISFLUENCY_RE.search(nfc))
    clean_score = 1.0
    if has_noise_tag:
        clean_score -= 0.25
    if has_laughter_tag:
        clean_score -= 0.25
    if has_disfluency:
        clean_score -= 0.10
    if len(transcript_search) == 0:
        clean_score -= 0.50
    return {
        "transcript_search": transcript_search,
        "transcript_mfa": transcript_search,
        "has_noise_tag": has_noise_tag,
        "has_laughter_tag": has_laughter_tag,
        "has_disfluency": has_disfluency,
        "clean_score": max(0.0, round(clean_score, 3)),
    }


def iter_words_with_offsets(transcript_search: str) -> Iterable[tuple[int, str, int, int]]:
    for word_index, match in enumerate(re.finditer(r"[가-힣]+", transcript_search or "")):
        yield word_index, match.group(0), match.start(), match.end()


def syllables_for_word(
    word: str,
    word_start: int,
    eojeol_index: int,
    num_eojeols: int,
) -> list[Syllable]:
    syllables: list[Syllable] = []
    hangul_chars = [ch for ch in word if is_hangul_syllable(ch)]
    for idx, ch in enumerate(hangul_chars):
        onset, nucleus, coda = decompose_syllable(ch)
        syllables.append(
            Syllable(
                char=ch,
                onset=onset,
                nucleus=nucleus,
                coda=coda,
                char_index=word_start + idx,
                eojeol_index=eojeol_index,
                syllable_index_in_eojeol=idx,
                eojeol_length=len(hangul_chars),
                num_eojeols=num_eojeols,
            )
        )
    return syllables


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.exists() and p.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(p)
        except ImportError:
            pass
    if p.exists() and p.suffix.lower() != ".parquet":
        return pd.read_csv(p)
    csv_fallback = p.with_suffix(".csv")
    if csv_fallback.exists():
        return pd.read_csv(csv_fallback)
    raise FileNotFoundError(f"Could not find {p} or fallback {csv_fallback}")


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".parquet":
        try:
            df.to_parquet(p, index=False)
            return p
        except (ImportError, ValueError):
            fallback = p.with_suffix(".csv")
            df.to_csv(fallback, index=False, encoding="utf-8-sig")
            return fallback
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def write_summary_csv(metrics: dict[str, object], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def coda_kind(coda: str) -> str:
    if coda == CODA_NONE:
        return "NO_CODA"
    if coda in COMPLEX_CODAS:
        return "COMPLEX_CODA"
    return "SIMPLE_CODA"


def onset_l_phonology_risk(prev_coda: str) -> str:
    if prev_coda == CODA_NONE:
        return "NONE"
    if prev_coda in COMPLEX_CODAS:
        return "COMPLEX_CODA_BEFORE_L"
    return f"C_PLUS_L_PREV_CODA_{prev_coda}"


def clamp_time(start: float, end: float, duration: float) -> tuple[float, float]:
    return max(0.0, start), min(duration, end)
