"""Integrate JARVIS-EvidenceVerifier into the candidate review stage.

Preregisters verification criteria, ingests the fixed model ranking evidence
(top-10 mean cosine) and its null distribution (random compound-gene pairs
from the same scoring matrix), and produces an uncertainty-aware conclusion
recorded in an append-only audit ledger.

Compliance: the model ranking was FROZEN before this verification ran; these
statistics never feed back into ranking, model training, or selection.

Vendored from JARVIS-EvidenceVerifier v0.5 (private, same owner) with the
package unmodified; only this integration layer is new.

Run from repo root:
    python scripts/verify_candidates.py
Outputs: results/candidates/ledger.sqlite, results/candidates/verification_report.*
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from jarvis_verify import engine  # noqa: E402

DB = ROOT / 'results/candidates/ledger.sqlite'
LEDGER_CSV = ROOT / 'results/candidates'
PLAN = {
    "topic": "ASK2027-candidate-verification",
    "question": "상위 10개 신규 후보(이미지 임베딩 유사도)는 무작위 화합물–유전자 쌍의 귀무분포 대비 유의하게 높은가?",
    "choice": "상위 10쌍 대비 귀무분포 비교 평가",
    "reason": "동일 스코어링 행렬의 무작위 쌍 2,000표본과 고정된 상위 10쌍 평균의 페어 비교",
    "unit": "cosine",
    "metric": "mean_cosine",
    "mode": "exploratory",
    "min_groups": 1,
    "statistics": {"level": 0.95, "uncertainty_kind": "bound"},
    "checks": [
        {"id": "separation-from-null", "a": "null", "b": "top10", "low": -2.0, "high": -0.3, "allow_missing": True},
    ],
}


def main():
    DB.parent.mkdir(parents=True, exist_ok=True)
    ledger = engine.Ledger(str(DB))
    pid = engine.register(ledger, PLAN)
    print("plan:", pid)
    # paired design: each group pairs one null draw with the fixed top-10
    # cohort mean (ranking frozen beforehand; verification never re-ranks)
    engine.ingest(ledger, pid, str(LEDGER_CSV / 'paired_scores.csv'),
                  source='paired-null-vs-frozen-top10-mean')
    result = engine.conclude(ledger, pid)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str)[:2000])
    out = LEDGER_CSV / 'verification_report.md'
    engine.render_report(ledger, pid, str(out))
    print('report written:', out)


if __name__ == '__main__':
    main()
