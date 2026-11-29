MOMENT continual pretrain "v3 no_max"(kamp_awesome_nomax_{small,base,large})를 이 서버에서 재현하려고 해. 원본 서버에서 이미 분석과 검증을 끝냈고, 필요한 코드는 번들로 가져왔어. 아래 순서대로 진행해 줘.

## 입력 (내가 채움)
- 번들 위치: <BUNDLE_DIR>   (nomax_repro_bundle.tar.gz를 푼 디렉토리)
- 데이터 루트: <DATA_ROOT>  (kamp_dataset/, awesome_industrial_dataset/ 가 들어 있음. 캐시는 아직 없음)
- 사용할 GPU: <GPU_ID>
- Python 환경 위치: <ENV_DIR>  (없으면 새로 만들어 줘)

## 이미 확정된 사실 (다시 조사하지 않아도 됨)
- 원본을 학습한 코드는 MFM repo 커밋 b112432이고, 번들의 mfm/이 바로 그 코드야. 최신 HEAD는 loss 정의(post-normalize)가 달라서 원본을 재현하지 못해. 번들의 mfm/ 코드는 수정하지 마.
- 하이퍼파라미터는 원본 train_config.json과 같고, run_pretrain_v3_nomax.sh에 그대로 들어 있어. 인자도 바꾸지 마.
- 원본 서버에서 small 모델 300 step 스모크 테스트를 돌려 원본과 1% 이내로 일치하는 걸 확인했어.

## 진행 순서
1. 번들의 README.md, run_pretrain_v3_nomax.sh, preflight.py를 먼저 읽어.
2. 환경 확인
   - GPU 상태(nvidia-smi), 디스크 여유, RAM을 확인해. 캐시에 약 26GB가 필요해.
   - <DATA_ROOT>에 kamp_dataset/(parquet 285개)와 awesome_industrial_dataset/가 있는지 확인해.
3. Python 환경
   - 3.10 기준으로 requirements.txt를 설치하고, 이어서 `pip install --no-deps momentfm==0.1.4`를 설치해.
   - torch는 이 서버의 CUDA 드라이버에 맞는 빌드로 설치해.
   - pyarrow는 반드시 있어야 해. 없으면 KAMP parquet 로딩이 에러 없이 0개로 끝나버려.
   - 설치가 끝나면 `import torch, momentfm, pyarrow`와 `torch.cuda.is_available()`를 확인해.
4. MOMENT 가중치
   - HF Hub에서 AutonLab/MOMENT-1-{small,base,large}를 받을 수 있는지 확인해.
   - 오프라인 서버면 나한테 알려줘. HF 캐시를 복사해서 HF_HOME으로 지정할 거야.
5. 실행
   - setsid/nohup으로 백그라운드에 띄워. 터미널 세션이 끊겨도 계속 돌아야 해.
   - 명령: `DATA_ROOT=<DATA_ROOT> PYTHON=<ENV_DIR>/bin/python GPU=<GPU_ID> bash run_pretrain_v3_nomax.sh`
   - 스크립트는 preflight를 먼저 돌려. preflight는 KAMP 윈도우를 만들고, Awesome 캐시를 처음 빌드한 뒤, 윈도우 개수를 원본과 비교해. 개수가 다르면 학습을 시작하지 않고 멈춰. 그다음 small → base → large 순서로 학습해.
6. 검증하고 나한테 보고할 것
   - preflight: KAMP 파일 258개, KAMP train 윈도우 321,357개, Awesome train/val 윈도우 11,537,586 / 1,487,775개, 에폭당 5,790 step이어야 해. 하나라도 다르면 멈추고 원인을 조사해서 알려줘.
   - 캐시: $CACHE_DIR/cache_config.json의 config_hash가 dfc81a09ba66572611b20311fd056580이어야 해.
   - loss: 각 모델의 `Step 100/200/300: avg_loss`를 README 표의 원본 값과 비교해. 이 값은 에폭 시작부터의 누적 평균이야. 차이가 대략 2%를 넘으면 알려줘.
     - small: 0.9146 / 0.7673 / 0.7104
     - base: 0.7395 / 0.6448 / 0.6074
     - large: 0.4838 / 0.4725 / 0.4661
   - 각 모델 학습이 끝나면 epoch별 val loss와 학습 시간을 원본과 비교해.
     - small: 0.4003 / 0.3945, 148분
     - base: 0.3886 / 0.3836, 386분
     - large: 0.3715 / 0.3673, 1155분

## 주의
- 스모크 테스트를 하더라도 `--max_steps`는 쓰지 마. LR 스케줄 전체 길이가 max_steps로 줄어서 warmup이 원본과 달라져. 짧게 보고 싶으면 2 epoch 설정 그대로 시작했다가 step 300 이후에 프로세스를 직접 종료해.
- 원본 코드는 NaN/Inf가 나온 step을 건너뛰고 기록하지 않아. 그래서 train_config.json의 step_train_losses 길이가 2×5,790보다 약 200 짧아. 정상이야.
- GPU를 다른 사용자가 쓰고 있으면 실행하기 전에 나한테 알려줘.
- sudo, 공유 디렉토리 삭제·덮어쓰기, git push처럼 되돌리기 어려운 작업은 하기 전에 나한테 확인받아.
