# 분석 논문 실험 셀 (RQ2, RQ5)

브랜치 `claude/project-thread-vblm9f`. 모든 셀은 Drive의 `Rerec_pakdd`에서 실행하고, 출력은 `logs/`에 `tee`로 남겨요. 런타임이 끊겨도 `run_experiments.py`를 다시 실행하면 끝난 run은 건너뛰어요.

## 0. 준비

**런타임 → 런타임 유형 변경 → GPU(A100 권장)** 를 먼저 고르세요. CPU 런타임이면 학습과 인코딩이 수십~수백 배 느려요. 비교하는 모델은 같은 GPU 종류에서 돌려야 해요.

T4(16GB)에서는 LLM-ESR의 유사 유저 계산이 메모리를 넘어요(`CUDA out of memory ... _sim_feats`). 가능하면 A100을 쓰고, T4라면 아래처럼 나눠서 계산해요. 값은 같고 dropout 난수만 달라지니, 한 번 정하면 모든 LLM-ESR run에 같은 값을 써요.

```python
%env SIM_CHUNK=1024
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

```python
%cd /content/drive/MyDrive/Rerec_pakdd
!git fetch -q origin claude/project-thread-vblm9f && git merge --ff-only FETCH_HEAD
import torch; assert torch.cuda.is_available(), "GPU 런타임이 아니에요: 런타임 유형을 GPU로 바꾸세요"
!nvidia-smi --query-gpu=name,memory.total --format=csv
!mkdir -p logs
%env SEEDS=42,43,44
```

데이터셋마다 쓸 임베딩 TAG를 확인해요. 메타데이터 TAG(`s_s2` 등)와 리뷰를 붙인 TAG(`s_s2_s3_s4` 등)가 있어야 해요.

```python
!ls data/beauty/handled/ | grep itm_emb_np_
!ls data/toys/handled/   | grep itm_emb_np_
```

아래 셀의 `META`, `REV`를 그 이름에 맞춰 바꿔 주세요. Toys는 같은 셀을 `DATASET=toys`로 다시 돌리면 돼요(Toys는 `python art/00_build_events.py`를 먼저 한 번).

```python
DS, META, REV = "beauty", "s_s2", "s_s2_s3_s4"
%env DATASET=$DS
```

## RQ2. causal mask와 평가 방식이 결론을 바꾸는가

ID-only SASRec과 LLM-ESR(메타 텍스트)을 causal mask 유무 × 샘플 100개 / 전체 순위의 4가지 설정으로 돌려요. 분할은 예전 결과와 같은 leave-one-out이에요.

```python
B = "--pop_source train"
for run, extra in [("rq2_nc_samp", B),
                   ("rq2_nc_full", B + " --full_rank"),
                   ("rq2_c_samp",  B + " --causal"),
                   ("rq2_c_full",  B + " --causal --full_rank")]:
    for model in ["sasrec", "llmesr_sasrec"]:
        !MODEL_NAME={model} TAGS={META} RUN={run} EXTRA_ARGS="{extra}" python run_experiments.py 2>&1 | tee -a logs/{DS}_{run}_{model}.log
```

`nc_samp`가 예전 방식(마스크 없음, 샘플 평가)이에요. 기대하는 그림은 "예전 방식에서는 best epoch이 0이고 텍스트 변형끼리 차이가 안 나다가, 고친 방식에서 순위와 차이가 달라진다"예요.

## RQ5. 고친 프로토콜로 다시 돌린 종단 비교

모두 `--causal --full_rank --pop_source train`이에요. 주 결과는 leave-one-out으로 내요. 이미 만든 MMR 리뷰는 각 유저의 검증·테스트 리뷰만 뺐기 때문에 leave-one-out에만 맞아요.

| 행 | 모델 | 무엇을 보나 |
| --- | --- | --- |
| SASRec | `sasrec` | ID만 |
| SASRec + 메타 | `art_sasrec --art_feats meta --art_gate none` | 메타 텍스트의 효과 |
| SASRec + 메타 + 리뷰 평균 | `art_sasrec --art_feats meta+profile --art_profile loo_revemb --art_gate none` | 리뷰 전체 평균 임베딩 |
| LLM-ESR (메타) | `llmesr_sasrec`, TAG=META | 기존 강한 베이스라인 |
| LLM-ESR (메타 + MMR 리뷰) = RERec | `llmesr_sasrec`, TAG=REV | 기존 방법 |

`loo_revemb`는 `art/02_signal_check.py`가 만든 파일이에요(bge-base로 돌렸으면 768차원).

```python
F = "--causal --full_rank --pop_source train"
runs = [("rq5_sasrec",  "sasrec",        META, F),
        ("rq5_meta",    "art_sasrec",    META, F + " --art_feats meta --art_gate none"),
        ("rq5_metarev", "art_sasrec",    META, F + " --art_feats meta+profile --art_profile loo_revemb --art_gate none"),
        ("rq5_llmesr",  "llmesr_sasrec", META, F),
        ("rq5_llmesr",  "llmesr_sasrec", REV,  F)]
for run, model, tag, extra in runs:
    !MODEL_NAME={model} TAGS={tag} RUN={run} EXTRA_ARGS="{extra}" python run_experiments.py 2>&1 | tee -a logs/{DS}_{run}_{model}_{tag}.log
```

시간 분할(누수 없음) 결과를 보조로 내려면 `F`에 `--split temporal`을 더하고, 리뷰 행은 `--art_profile temporal_revemb`를 써요. RUN 이름은 `t_` 등으로 구분해요. 이때 LLM-ESR은 유사 유저를 T1 이전 데이터로 다시 만들어야 해서 OpenAI 임베딩 비용이 들어요(`SPLIT=temporal python 9.user_embedding.py`, 그다음 `data/`에서 `SPLIT=temporal python retrival_users.py`). MMR 리뷰 행(REV)은 시간 분할에서는 빼요.

## 결과 정리와 유의성

```python
R = f"results/{DS}"
# RQ2: 설정별 요약 (best epoch, 학습 epoch 수 포함)
for run in ["rq2_nc_samp", "rq2_nc_full", "rq2_c_samp", "rq2_c_full"]:
    for model in ["sasrec", "llmesr_sasrec"]:
        !MODEL_NAME={model} TAGS={META} RUN={run} python run_experiments.py --summary 2>&1 | tee -a logs/{DS}_summary.log

# RQ5: SASRec+메타를 기준으로 그룹별 차이와 95% CI, p값 (@10, @20)
base = f"{R}/rq5_meta/art_sasrec/{META}"
others = f"{R}/rq5_sasrec/sasrec/{META} {R}/rq5_metarev/art_sasrec/{META} {R}/rq5_llmesr/llmesr_sasrec/{META} {R}/rq5_llmesr/llmesr_sasrec/{REV}"
for k in [10, 20]:
    !python analysis/breakdown.py {base} {others} --base {base} --k {k} 2>&1 | tee -a logs/{DS}_rq5_breakdown_k{k}.log
```

`logs/` 폴더의 `*_summary.log`와 `*_breakdown_*.log`를 공유해 주시면 표와 그림으로 정리해 드릴게요.

## 순서 제안

1. Beauty RQ2 (8 설정 × 3 seeds = 24 run. 첫 run의 시간을 보고 전체 시간을 가늠해요)
2. Beauty RQ5
3. Toys RQ2, RQ5
4. 시간이 남으면 시간 분할 보조 실험
