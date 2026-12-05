# ART Colab 실행 셀

브랜치: `claude/project-thread-vblm9f`. 기존 `claude/project-thread-nvpwz3`(causal mask 수정, sasrec 베이스라인, breakdown)을 포함해요.

## 0. 준비 (한 번)

```python
%cd /content/drive/MyDrive/Rerec_pakdd
!git status --short          # 수정한 파일이 있으면 먼저 확인
!git stash                   # 로컬 수정 보관 (data/ 는 git이 관리하지 않아 그대로 남아요)
!git fetch origin claude/project-thread-vblm9f
!git checkout -B art FETCH_HEAD
!pip -q install sentence-transformers
%env DATASET=beauty
%env MONTHS=12
```

`00_build_events.py`는 `data/handled/recent12_kcore3_kreps5_beauty_aff.parquet`(5단계 산출물)와 `data/beauty/handled/id_map.json`, `inter_seq.txt`가 같은 실행에서 나온 것인지 확인하고, 다르면 멈춰요. 그럴 땐 Beauty 1~7단계를 다시 돌려 주세요.

## 1. 1주차 사전 점검 (LLM 호출 없음, 결과를 공유해 주세요)

```python
!python art/00_build_events.py      # 시각 붙은 이벤트 표 + 시간 분할 (수 초)
!python art/01_review_stats.py      # 점검 A: tail 아이템의 학습 기간 리뷰 수
!python art/02_signal_check.py      # 점검 B: GPU에서 몇 분 (MiniLM)
```

- 점검 A는 "tail 테스트 아이템 중 리뷰 2개 이하 비율"을 보여 줘요. 50%를 넘으면 H1이 성립해요.
- 점검 B 마지막 줄이 `GO`면 3단계로 가요. `NO-GO`면 숫자를 보고 분석 논문 쪽으로 방향을 정해요.

## 2. causal + full ranking으로 기준선 다시 돌리기 (점검과 별개로 바로 시작 가능)

메타데이터 임베딩은 제목·카테고리·설명이 모두 들어간 `s_s2_s3`로 통일해요. 없으면 먼저 만들어요 (OpenAI 임베딩, 몇 달러 수준).

```python
!PARTS=s,s2,s3 python 8.item_embedding.py
COMMON = "--causal --full_rank --pop_source train --split temporal"
%env SEEDS=42,43,44
%env TAGS=s_s2_s3
!MODEL_NAME=sasrec RUN=t_sasrec EXTRA_ARGS="{COMMON}" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_meta EXTRA_ARGS="{COMMON} --art_feats meta --art_gate none" python run_experiments.py
```

LLM-ESR를 시간 분할로 돌리려면 유사 유저를 T1 이전 데이터로 다시 만들어야 해요 (OpenAI 임베딩 사용).

```python
!SPLIT=temporal python 9.user_embedding.py
%cd data
!SPLIT=temporal python retrival_users.py
%cd ..
!RUN=t_llmesr EXTRA_ARGS="{COMMON}" python run_experiments.py
```

leave-one-out 결과도 함께 보고하려면 `COMMON`에서 `--split temporal`을 빼고 RUN 이름을 `l_...`로 바꿔요.

## 3. aspect 프로필 (점검 B가 GO일 때)

```python
import os; os.environ["OPENAI_API_KEY"] = "sk-..."     # 또는 아래 vLLM
%env ASPECT_MODEL=gpt-5-mini                          # 현재 가격표를 보고 정하기
!python art/03_aspect_schema.py                        # aspects.json 생성 → 열어서 손으로 정리
!DRY_RUN=1 python art/04_aspect_label.py               # 리뷰 수, 호출 수, 토큰 추정치만 출력
!N_WORKERS=8 python art/04_aspect_label.py             # 끊겨도 다시 실행하면 이어서 해요
!EXPORT_SAMPLE=200 python art/04_aspect_label.py       # 사람 검수용 CSV (라벨 일치도 보고용)
!python art/05_build_profiles.py                       # 프로필, g, κ 선택표 출력
```

5단계의 예측기 g는 `itm_emb_np_s_s2_s3.pkl`을 쓰고, 없으면 `s_s2`, `s` 순으로 찾아요.

API 대신 Colab GPU에서 공개 모델을 쓰려면:

```python
!pip -q install vllm
!nohup vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 > vllm.log 2>&1 &
%env OPENAI_BASE_URL=http://localhost:8000/v1
%env OPENAI_API_KEY=EMPTY
%env ASPECT_MODEL=Qwen/Qwen2.5-7B-Instruct
```

누수 실험(RQ0)까지 하려면 4단계를 `LABEL_ALL=1`로 한 번 더 돌린 뒤 5단계를 다시 실행해요.

## 4. ART와 ablation 학습

```python
P = "temporal"
!MODEL_NAME=art_sasrec RUN=t_art     EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_shrink" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_obs     EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_obs" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_pred    EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_pred" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_revemb  EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_revemb" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_nogate  EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_shrink --art_gate none" python run_experiments.py
!MODEL_NAME=art_sasrec RUN=t_learned EXTRA_ARGS="{COMMON} --art_feats meta+profile --art_profile {P}_shrink --art_gate learned" python run_experiments.py
```

주 표는 `SEEDS=42,43,44,45,46`, ablation은 3 seeds로 돌려요. 모든 비교 모델은 같은 GPU 종류에서 돌려요.

## 5. 그룹별 분석과 유의성

```python
R = "results/beauty"
!python analysis/breakdown.py {R}/t_meta/art_sasrec/s_s2_s3 {R}/t_art/art_sasrec/s_s2_s3 {R}/t_sasrec/sasrec/s_s2_s3 --base {R}/t_meta/art_sasrec/s_s2_s3
!python analysis/breakdown.py {R}/t_meta/art_sasrec/s_s2_s3 {R}/t_art/art_sasrec/s_s2_s3 --base {R}/t_meta/art_sasrec/s_s2_s3 --k 20
```

`evidence 0 / 1-2 / 3-9 / 10+` 줄이 H3(리뷰가 거의 없는 아이템에서의 이득)을 보여 줘요. TAG가 다른 폴더도 같은 테스트 유저라면 비교돼요.
