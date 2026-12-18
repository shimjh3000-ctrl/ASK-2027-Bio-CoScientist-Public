# ASK-2027-Bio-CoScientist-Public

ASK 2027 기반바이오 Track 1 연구의 **공개 재현 코드** 저장소입니다.
Cell Painting 현미경 이미지 임베딩(OpenPhenom, RxRx3-core) 기반으로 채널 누락 강건성(channel dropout) 학습과 후보 검증(evidence verification)을 재현하는 파이프라인을 담고 있습니다.

**English:** Public reproducibility package for an ASK 2027 Track 1 entry: OpenPhenom/RxRx3-core baseline reproduction, channel-dropout robustness training, and a preregistered evidence-verification engine for candidate review.

> 대회 전략 문서, 후보 약물–유전자 쌍, 검증 결과 등 민감 자료는 별도 비공개 저장소에서 관리되며 이 저장소에는 포함되지 않습니다. Competition strategy documents, candidate pairs, and verification results are kept in a separate private repository.

## 구성

- `scripts/pkg/` — OpenPhenom-S/16 모델 정의 (MAE/ViT, 채널 무관 I/O)
- `scripts/train_channel_dropout*.py` — 채널 dropout 강건성 학습 (프로토콜 사전등록 → 스모크 → 전체 규모)
- `scripts/verify_candidates*.py` — EvidenceVerifier 연동 후보 검증 (v1: p99 마진, v2: rank-based·허브 보정)
- `scripts/run_baseline.py`, `scripts/run_real_inference.py` — EFAAR 기준선 재현·실데이터 추론
- `src/jarvis_verify/` — 표준 라이브러리 기반 근거 검증 엔진 (append-only 감사 원장 포함)
- `src/provenance/` — 실행 메니페스트·출처 기록 모듈
- `.github/workflows/` — GitHub Actions 재현 실행 (baseline, full-baseline, channel-dropout-full)
- `tests/` — OpenPhenom I/O 계약 테스트 (1/3/5/6 채널 → 고정 384-d, 결정론적)

## 재현 실행

수동 실행 또는 GitHub Actions(workflow_dispatch)로 실행합니다. CPU 전용, 공개 데이터(recursionpharma/rxrx3-core)만 사용합니다.

```bash
python scripts/train_channel_dropout_full.py --n_wells 500
```

## 출처

- EFAAR 벤치마크: source commit `2935f21f84898fc26e2a9a40bdaee685c8e63fb6`
- 데이터: [recursionpharma/rxrx3-core](https://huggingface.co/datasets/recursionpharma/rxrx3-core)
- 검증 엔진: JARVIS-EvidenceVerifier v0.5 기반 벤더링

## 라이선스

연구 재현 목적으로 자유롭게 사용할 수 있습니다.
