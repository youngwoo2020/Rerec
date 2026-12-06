# Full ranking 점검 셀 (RQ2/RQ5 전에)

브랜치 `claude/project-thread-catos5` (vblm9f + 이어하기 코드가 이미 합쳐져 있어요). Drive의 `Rerec_pakdd`에서 실행해요. **지금 L4에서 돌고 있는 RQ2 세션과는 다른 Colab 세션(T4로 충분)** 에서 돌리세요. 같은 폴더를 쓰니 코드만 받고 RQ2 쪽 파일은 건드리지 않아요.

## 무엇을 확인하나

합성 데이터(CPU)에서 확인한 것:

- 평가 코드(full rank 점수, 아이템 번호, 정렬 방향)는 맞아요.
- causal mask 없는 SASRec은 학습 중 "다음 아이템을 옆 칸에서 베끼는" 지름길만 배워서, full rank 성능이 인기도 순위 수준에서 멈추고 best epoch이 초반, 20 epoch 뒤 조기 종료돼요. Beauty `rq2_nc_full`과 같은 모양이에요.
- causal mask를 켜면 정상적으로 배우지만, 처음 몇~십여 epoch 동안 인기도 수준에서 평평하다가 올라가요. 이 평평한 구간이 patience(20)보다 길면 best epoch 0-1로 끝나요. lr 0.003이면 시작이 빨라졌어요.

Beauty에서 causal인데도 0.010인 이유가 (a) 이 평평한 구간에서 조기 종료된 것인지, (b) 테스트 정답이 학습에 거의 안 나온 아이템이라 ID 모델로는 원래 못 맞히는 것인지를 아래 두 셀로 가려요.

## 1. 데이터 진단 (CPU, 1분 정도)

```python
%cd /content/drive/MyDrive/Rerec_pakdd
!git fetch -q origin claude/project-thread-catos5 && git checkout FETCH_HEAD -- analysis/diagnose_full_rank.py art/FULL_RANK_CHECK.md
!python analysis/diagnose_full_rank.py --dataset beauty 2>&1 | tee logs/beauty_full_rank_diag.txt
```

보는 값: `pop`(인기도 순위)와 `item-kNN`(직전 아이템 다음에 자주 나온 아이템)의 HR@10, 정답 아이템이 학습에 0번/1-2번 나온 비율.

## 2. SASRec 학습 예산 점검 (GPU, seed 42 하나)

causal + full rank로, epoch을 200까지 늘리고 patience 50으로 돌려요. lr 기본(0.001)과 0.003 두 개.

```python
%cd /content/drive/MyDrive/Rerec_pakdd
!git fetch -q origin claude/project-thread-catos5 && git checkout FETCH_HEAD -- analysis/diagnose_full_rank.py art/FULL_RANK_CHECK.md
%env DATASET=beauty
%env SEEDS=42
B = "--pop_source train --causal --full_rank --eval_init --num_train_epochs 200 --patience 50"
for run, extra in [("frchk_lr1", B), ("frchk_lr3", B + " --lr 0.003")]:
    !MODEL_NAME=sasrec TAGS=s_s2 RUN={run} EXTRA_ARGS="{extra}" python run_experiments.py 2>&1 | tee -a logs/beauty_{run}.log
```

결과 보기 (epoch별 검증 HR@10):

```python
!for r in frchk_lr1 frchk_lr3; do echo == $r; grep -oE "\[EVAL\] epoch=-?[0-9]+ HR@10=[0-9.]+ NDCG@10=[0-9.]+" results/beauty/$r/sasrec/s_s2/seed42.log | awk 'NR%5==1'; grep -E "best epoch|Trained epochs|\[TEST\]" results/beauty/$r/sasrec/s_s2/seed42.log; done
```

`logs/beauty_full_rank_diag.txt`와 위 출력을 공유해 주세요.

- 20 epoch 넘어서 HR@10이 올라가면 → (a). RQ2/RQ5의 causal run은 epoch/patience(또는 lr)를 늘려서 다시 돌려요.
- 200 epoch 내내 `pop` 수준이고, 진단에서 정답의 상당 부분이 학습 0-2회 아이템이면 → (b). 버그가 아니라 데이터 특성이고, 논문에서는 그대로 보고하면서 텍스트(LLM-ESR)가 cold 아이템에서 얼마나 돕는지로 연결해요.
