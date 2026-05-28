# Collection Assessment Snapshot

Snapshot from the source workspace `data/youtube/keywords2/_reports/keyword_collection_status.csv`.

## Counts

| Keyword | Slug | Accepted Rows | Accepted Videos | Download OK | No-hit Rate |
|---|---:|---:|---:|---:|---:|
| 물놀이 | water_play | 20 | 8 | 35 | 0.553 |
| 횡단로 | crosswalk_road | 20 | 18 | 151 | 0.842 |
| 무한리필 | unlimited_refill | 20 | 5 | 7 | 0.091 |
| 난리 | uproar | 22 | 13 | 74 | 0.716 |
| 음운론 | phonology | 22 | 12 | 116 | 0.836 |
| 원룸 | one_room | 25 | 7 | 31 | 0.490 |
| 입원료 | hospitalization_fee | 27 | 8 | 74 | 0.710 |
| 선릉 | seolleung | 28 | 9 | 29 | 0.417 |
| 칼날 | blade_edge | 32 | 7 | 24 | 0.347 |
| 상견례 | sanggyeollye | 33 | 7 | 48 | 0.554 |
| 달나라 | moon_country | 35 | 8 | 23 | 0.300 |
| 노근리 | nogeunri | 46 | 6 | 23 | 0.270 |
| 논란 | controversy | 46 | 10 | 19 | 0.164 |
| 대관령 | daegwallyeong | 53 | 8 | 30 | 0.276 |
| 생산량 | production_volume | 54 | 11 | 29 | 0.186 |
| 공권력 | state_power | 74 | 6 | 18 | 0.140 |
| 온라인 | online | 81 | 9 | 21 | 0.129 |
| 언론 | press_media | 110 | 9 | 19 | 0.081 |
| 신라면 | shinramyun | 148 | 13 | 22 | 0.057 |
| 신라 | silla | 230 | 9 | 14 | 0.021 |

Aggregate:

- Keywords: 20
- Accepted clips: 1,126
- Minimum accepted clips per keyword: 20
- Median accepted clips per keyword: 34
- Sum of accepted video counts by keyword: 183
- Weighted ASR no-hit rate over candidates: 0.346

## Is This A General Collector?

It is a usable general keyword collector in the engineering sense: the same pipeline accepted 20 distinct Korean targets across food, place, social, academic, institutional, and phonological terms without a bespoke script per word.

It is not yet a fully hands-off general collector in the research-production sense:

- Yield is highly keyword-dependent. `신라`, `신라면`, `언론`, and `온라인` were easy; `횡단로`, `음운론`, `입원료`, and `난리` required many downloads or stronger filtering.
- Some keywords rely on registered ASR variants. This is acceptable for collection, but variants must be audited because broad variants can admit false positives.
- Accepted rows can be concentrated in a few videos. The row count target is met, but video-level balance should be considered for statistical use.
- Transcript/caption cues are useful for focusing ASR, but accepted status still needs local audio ASR evidence.
- YouTube rate limits and bot-gate behavior require conservative sleeps, resumable manifests, and structured retry logs.

## Practical Judgment

The pipeline is general enough to be a reusable extractor for arbitrary Korean keyword collection, provided the user supplies or reviews:

- target keyword and ASR variants,
- policy profile for official/uncertain channels,
- acceptable query families,
- target row/video caps for downstream balance.

For unattended large-scale use, the next missing layer is a stricter automatic variant validator and a scheduler that allocates budget by per-query yield while enforcing per-video caps.
