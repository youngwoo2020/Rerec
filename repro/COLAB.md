# LLM-ESR 원 논문 설정 재현: causal mask 유무 비교

브랜치 `claude/project-thread-uiilh1` (= `claude/project-thread-catos5` + 재현용 스크립트).

목표는 LLM-ESR(NeurIPS'24) 논문 Table 1의 설정을 그대로 두고 **원래 코드(마스크 없음)** 와 **`--causal`로 고친 코드**를 같은 데이터·같은 seed로 돌려, 보고된 향상(전체, tail item, tail user)이 얼마나 달라지는지 보는 것이에요.

## 무엇이 upstream과 같고 무엇이 다른가

같은 것 (upstream `experiments/<ds>.bash`, 논문 4.1절)

- 데이터: 저자가 공개한 전처리 파일 그대로(Google Drive id `1MpBUjCDLiFIEODTnopSCzDAnS8RzO9aV`, upstream README 링크). `inter.txt`, `itm_emb_np.pkl`(ada-002), `pca64_itm_emb_np.pkl`, `sim_user_100.pkl`을 다시 만들지 않고 씀
- 평가: leave-one-out, 정답 1개 + 안 본 아이템 100개 무작위 샘플, H@10 / N@10, seed 42·43·44
- 하이퍼파라미터: hidden 64, batch 128, max_len 200, 200 epochs, patience 20, `--freeze --user_sim_func kd --alpha 0.1 --use_cross_att`
- tail/head 구분: upstream 코드 기준(아이템 인기도 < `ts_item`, 유저 길이 < `ts_user`, 인기도는 전체 상호작용으로 계산). Yelp 12/13, Fashion 3/4, Beauty 9/4
- 모델 코드: `models/`의 LLM-ESR·SASRec 본체는 upstream과 같음. 바뀐 것은 `--causal` 플래그(기본 꺼짐), 유사 유저 계산의 `no_grad`(값 동일, 메모리만 절약), 이어하기·로그·`test_ranks.npz` 저장뿐

다른 것

- `--causal`을 켜면 SASRec self-attention에 `attn_mask`(upstream에서 주석 처리된 그 마스크)를 넣고, dual-view cross-attention(`Multi_CrossAttention`)에도 미래 위치 마스크를 더함
- SASRec ID-only 베이스라인은 upstream bash에 없어서 같은 코드의 `SASRec_seq`(`--model_name sasrec`)로 돌림. 논문 Table 1의 SASRec 행과 비교용
- GPU/PyTorch 버전이 달라서(V100 + torch 1.12 → Colab T4/L4 + 최신 torch) 소수점 셋째 자리 정도는 안 맞을 수 있음. 그래서 논문 숫자 대신 **우리가 돌린 non-causal 결과를 기준선**으로 씀

## 0. 준비 (노트북마다 한 번)

**런타임 → 런타임 유형 변경 → GPU** 를 먼저 고르세요. 같은 모델의 non-causal과 causal은 반드시 같은 GPU 종류에서 돌려요.

```python
from google.colab import drive; drive.mount('/content/drive')
import torch; assert torch.cuda.is_available(), "GPU 런타임이 아니에요"
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

RERec 작업 폴더(`Rerec_pakdd`)의 `data/beauty`를 덮어쓰지 않도록 **별도 폴더**에 새로 받아요. 이 셀은 처음 한 번만 돌리면 돼요.

```python
%cd /content/drive/MyDrive
URL = !git -C Rerec_pakdd remote get-url origin
!test -d LLMESR_repro || git clone -q -b claude/project-thread-uiilh1 {URL[0]} LLMESR_repro
%cd /content/drive/MyDrive/LLMESR_repro
!git fetch -q origin claude/project-thread-uiilh1 && git merge --ff-only FETCH_HEAD
!git log --oneline -1
```

다음 세션부터는 위 셀 중 `%cd`, `git fetch/merge` 두 줄만 돌리면 돼요.

## 1. 저자 공개 데이터 받기 (한 번)

```python
%cd /content/drive/MyDrive/LLMESR_repro
!pip -q install gdown
!mkdir -p upstream_dl && cd upstream_dl && gdown 1MpBUjCDLiFIEODTnopSCzDAnS8RzO9aV
!ls -la upstream_dl
```

`gdown`이 "Too many users have viewed or downloaded this file"로 실패하면, 브라우저에서 [README의 링크](https://drive.google.com/file/d/1MpBUjCDLiFIEODTnopSCzDAnS8RzO9aV/view)를 열어 **내 드라이브에 바로가기 추가**를 하고, 그 파일 경로를 아래 셀에 넣으세요.

```python
import glob
ARCHIVE = glob.glob("upstream_dl/*")[0]   # 바로가기를 썼다면 "/content/drive/MyDrive/<파일 이름>"
!python repro/setup_upstream_data.py "{ARCHIVE}" 2>&1 | tee logs_setup.txt
```

출력에서 세 데이터셋 모두 `-> OK`(유저·아이템 수가 논문 Table 3과 같음)인지 확인하세요. `DIFFERS FROM PAPER`이거나 파일을 못 찾으면 출력 전체를 보내 주세요.

## 2. 실행

설정은 환경 변수로 넘겨요. `RUN=up_nc`는 원래 코드(마스크 없음), `RUN=up_c`는 `--causal`이에요. 결과는 `results/<ds>/<RUN>/<model>/ada/seed<N>.log`와 `seed<N>_ranks.npz`에 쌓여요. 끊기면 같은 셀을 다시 돌리면 끝난 run은 건너뛰고, 학습 중이던 seed는 마지막 epoch 다음부터 이어가요.

노트북 두 개로 나눠 돌리는 걸 권해요. **노트북 A(T4)** 는 SASRec, **노트북 B(L4가 되면 L4, 아니면 T4)** 는 LLM-ESR. 둘 다 같은 `LLMESR_repro` 폴더를 써도 괜찮아요.

```python
%cd /content/drive/MyDrive/LLMESR_repro
!mkdir -p logs
TS = {"fashion": (3, 4), "yelp": (12, 13), "beauty": (9, 4)}
COMMON = "TAGS=ada BATCH=128 EPOCHS=200 PATIENCE=20"

def run(model, datasets=("fashion", "yelp", "beauty"), seed_rounds=("42", "43,44")):
    # seed 42를 세 데이터셋 모두 먼저 끝내고, 그다음 43·44
    for seeds in seed_rounds:
        for ds in datasets:
            tu, ti = TS[ds]
            for r, extra in [("up_nc", ""), ("up_c", "--causal")]:
                !DATASET={ds} MODEL_NAME={model} RUN={r} SEEDS={seeds} TS_USER={tu} TS_ITEM={ti} {COMMON} EXTRA_ARGS="{extra}" python run_experiments.py 2>&1 | tee -a logs/{ds}_{r}_{model}.log
```

노트북 A:

```python
run("sasrec")
```

노트북 B:

```python
run("llmesr_sasrec")
```

T4에서 LLM-ESR이 `CUDA out of memory ... _sim_feats`로 멈추면 노트북 B 맨 위에서 아래를 켜고 다시 돌리세요. 한 번 켜면 그 GPU에서 도는 LLM-ESR run 전체에 같은 값을 써요(값은 같고 dropout 난수만 달라짐).

```python
%env SIM_CHUNK=1024
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 예상 시간

아래는 이전 Beauty 1Y 실행(L4에서 LLM-ESR seed당 약 1.5시간, batch 512, 50 epoch 상한)에서 거꾸로 짐작한 값이라 오차가 커요. batch가 128로 줄고 epoch 상한이 200이라 더 길어질 수 있어요. 첫 Fashion run이 끝나면 로그의 epoch당 시간으로 다시 계산해 드릴게요.

| 데이터셋 (상호작용 수) | SASRec, seed당 (T4) | LLM-ESR, seed당 (T4) | LLM-ESR, seed당 (L4) |
|---|---|---|---|
| Fashion (~3.5만) | 5~15분 | 15~40분 | 10~25분 |
| Yelp (~19만) | 30분~1.5시간 | 2~5시간 | 1.5~3시간 |
| Beauty (~40만) | 1~3시간 | 4~10시간 | 3~6시간 |

조건 2개 × seed 3개라 전체는 SASRec 노트북 약 10~25시간, LLM-ESR 노트북 약 40~90시간(T4)으로 봐요. causal 쪽은 plateau가 길어서(이전 진단) 보통 더 오래 돌아요. seed 42 한 바퀴(전체의 1/3)만 끝나도 결론의 방향은 볼 수 있어요.

## 3. 결과 보기

진행 중에도 언제든 돌려도 돼요. 끝난 seed만 집계해요.

```python
%cd /content/drive/MyDrive/LLMESR_repro
!python repro/summarize.py --csv results/repro_table.csv 2>&1 | tee logs/repro_summary.txt
```

데이터셋마다 논문 숫자 / non-causal / causal 세 줄씩, Table 1과 같은 다섯 열(Overall, Tail Item, Head Item, Tail User, Head User)의 H@10/N@10과, 각 설정에서 LLM-ESR이 SASRec보다 몇 % 나은지가 나와요.

봐야 할 것

1. **재현 확인**: non-causal 행이 논문 행과 비슷한가(특히 Overall). 많이 다르면 그 차이부터 보고해요.
2. **향상 변화**: non-causal의 gain과 causal의 gain 비교, 특히 Tail Item·Tail User 열.
3. **best epoch**: run 상태 확인은 아래처럼 해요. non-causal이 아주 이른 epoch에서 멈추는지 봐요.

```python
!DATASET=beauty MODEL_NAME=llmesr_sasrec RUN=up_nc TAGS=ada python run_experiments.py --summary
```

유저 단위 차이의 신뢰구간(같은 모델의 non-causal 대비 causal 등)은 기존 스크립트로 봐요.

```python
!python analysis/breakdown.py results/beauty/up_nc/llmesr_sasrec/ada results/beauty/up_c/llmesr_sasrec/ada \
    --base results/beauty/up_nc/llmesr_sasrec/ada --ts_item 4 --ts_user 9
```

`logs/repro_summary.txt` 내용을 보내 주시면 표와 해석을 정리해 드릴게요.

## (선택) GRU4Rec 백본

GRU4Rec 자체는 원래 causal이지만, LLM-ESR-GRU4Rec도 같은 `Multi_CrossAttention`(미래 위치를 막지 않음)을 쓰기 때문에 같은 누출이 있을 수 있어요. 여유가 있으면 Fashion에서만 확인해요(seed당 수십 분).

```python
run("llmesr_gru4rec", datasets=("fashion",))
```
