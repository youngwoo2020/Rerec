# ART: Aspect-bridged Review Transfer

리뷰를 아이템 텍스트에 붙이는 대신, 리뷰가 많은 head 아이템에서 "메타데이터 → 리뷰 aspect 프로필" 관계를 배워 리뷰가 거의 없는 tail 아이템에 옮기는 방법이에요. 설계 문서: https://claude.ai/artifact/8VdM8kbq3EAWWJ2e5kkWFe

기존 파이프라인(1~9단계, `main.py`, `run_experiments.py`, `analysis/breakdown.py`)은 그대로 쓰고, ART에 필요한 부분만 `art/`와 `models/ART.py`에 새로 만들었어요. 모든 ART 산출물은 `data/<dataset>/handled/art/`에 저장돼요.

## 단계

| 단계 | 스크립트 | LLM/GPU | 하는 일 |
| --- | --- | --- | --- |
| 0 | `art/00_build_events.py` | 없음 | 상호작용(=리뷰)마다 시각을 붙인 표, 전역 시간 분할(T1, T2) |
| A | `art/01_review_stats.py` | 없음 | 사전 점검 A: tail 아이템의 학습 기간 리뷰 수 (H1) |
| B | `art/02_signal_check.py` | GPU 권장 | 사전 점검 B: 리뷰에 메타데이터에 없는 신호가 있고, 메타데이터로 예측해 옮길 수 있는지 |
| 3 | `art/03_aspect_schema.py` | LLM 몇 번 | 도메인별 aspect 목록 제안 → 사람이 한 번 정리 |
| 4 | `art/04_aspect_label.py` | LLM (주 비용) | 리뷰마다 aspect 긍정/부정 라벨 (재시작 가능) |
| 5 | `art/05_build_profiles.py` | 없음 | 아이템 프로필, 예측기 g, shrinkage(κ 자동 선택) |
| 학습 | `main.py --model_name art_sasrec` | GPU | ID + gate × 프로필 |

## 누수 규칙 (`art/common.py: available`)

- `loo`: 각 유저의 마지막 2개(검증·테스트) 상호작용 리뷰는 안 써요. 다른 유저가 나중에 쓴 리뷰는 남아 있어요(논문에 명시할 잔여 누수).
- `temporal`: T1 이전 리뷰만 써요. 주 평가 프로토콜이에요.
- `all`: 일부러 새는 버전. 누수 실험(RQ0) 전용이고 `LABEL_ALL=1`일 때만 만들어져요.

aspect 스키마, 예측기 g, κ, 인기도 구간은 모두 학습 리뷰로만 만들어요.

## main.py에 추가된 옵션

| 옵션 | 뜻 |
| --- | --- |
| `--split temporal` | 전역 시간 분할로 학습·평가 (기본 `loo`) |
| `--full_rank` | 100개 샘플 대신 전체 아이템 순위 (SASRec 계열) |
| `--mask_seen` | full rank에서 이미 본 아이템 제외 |
| `--pop_source train` | head/tail 구분을 학습 상호작용만으로 (기본 `all`은 예전 방식) |
| `--model_name art_sasrec` | ART 모델 |
| `--art_feats profile / meta / meta+profile` | 보조 특징 |
| `--art_profile loo_shrink` | `art/profile_<이름>.pkl` (`{loo,temporal,all}_{obs,pred,shrink,revemb}`) |
| `--art_gate count / none / learned` | 섞는 방식 |

새 실험은 모두 `--causal --full_rank --pop_source train`으로 돌려요. 기본값은 예전 결과가 재현되도록 그대로 뒀어요.

## 실험 표 ↔ 실행 설정

| 표의 행 | 설정 |
| --- | --- |
| SASRec (ID) | `--model_name sasrec` |
| SASRec + 메타 텍스트 | `art_sasrec --art_feats meta --art_gate none` |
| LLM-ESR | `llmesr_sasrec` (temporal이면 `SPLIT=temporal`로 유저 임베딩·유사 유저 다시 만들기) |
| 원문 리뷰 평균 (RERec 계열) | `art_sasrec --art_feats meta+profile --art_profile <p>_revemb` |
| 관측 프로필만 (ASER식, 전이 없음) | `--art_profile <p>_obs` |
| 예측 프로필만 | `--art_profile <p>_pred` |
| **ART** | `art_sasrec --art_feats meta+profile --art_profile <p>_shrink --art_gate count` |
| gate ablation | `--art_gate none / learned` |
| 누수 실험 RQ0 | `--art_profile all_shrink` vs `loo_shrink` |

`<p>`는 `--split`과 같은 프로토콜(`loo` 또는 `temporal`)이어야 해요.
