"""EvidenceVerifier v2: follow-up checks after MIXED verdict (commit 2a586fe).

Implements the three agreed improvements, all registered BEFORE evidence
submission (exploratory mode, post-ranking only; never feeds back into
ranking or training):

  (a) margin re-registered on the null 99th percentile (0.2914) instead of
      the original absolute 0.3 margin that ignored the heavy right tail;
  (b) rank-based test: per-candidate empirical p against the same 2,000
      null draws, one-added numerator (1/2001 minimum resolution);
  (c) hub correction via two-way centering of the scoring matrix
      (compound-mean and gene-mean removed), which cancels hub-driven
      cosine inflation for both promiscuous compounds and hub genes.

Inputs (produced by scripts/gen_verify_v2_data.py, deterministic):
  results/candidates/verify_v2/p99_margin.csv
  results/candidates/verify_v2/rank_based.csv
  results/candidates/verify_v2/hub_corrected.csv
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jarvis_verify import engine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'candidates' / 'verify_v2'
LEDGER = ROOT / 'results' / 'candidates' / 'ledger_v2.sqlite'

PLAN = {
    "topic": "ASK2027-candidate-verification-v2",
    "question": "상위 10개 후보는 귀무 상위 꼬리를 보정한 기준(p99 마진·순위검정·허브 보정)에서도 무작위 쌍 대비 유의하게 높은가?",
    "choice": "세 가지 보정 검정 모두 통과 시 귀무 분리 지지",
    "reason": "MIXED 판정 원인(귀무 우측 꼬리 z=4.4~7.3, 12/2000)에 대한 사후 개선 3종. 순위는 이미 고정되어 검증 결과는 랭킹·학습에 반영되지 않음",
    "metric": "cosine / empirical p",
    "unit": "cosine",
    "mode": "exploratory",
    "min_groups": 10,
    "statistics": {"level": 0.95, "uncertainty_kind": "bound"},
    "checks": [
        {"id": "p99-margin", "a": "p99", "b": "cand", "low": -1.0, "high": -0.05, "unit": "cosine"},
        {"id": "rank-empirical-p", "a": "emp_p", "b": "zero", "low": 0.0, "high": 0.05, "unit": "p"},
        {"id": "hub-corrected-separation", "a": "p99_res", "b": "cand_res", "low": -1.0, "high": -0.05, "unit": "resid_cosine"},
    ],
}


def main():
    if LEDGER.exists():
        LEDGER.unlink()
    ledger = engine.Ledger(str(LEDGER))
    pid = engine.register(ledger, PLAN)
    print('plan:', pid)
    for name, source in [
        ('p99_margin.csv', 'null-p99-margin-reregistered'),
        ('rank_based.csv', 'per-candidate-empirical-p-vs-null-n2000'),
        ('hub_corrected.csv', 'two-way-centered-residual-cosines'),
    ]:
        engine.ingest(ledger, pid, str(DATA / name), source=source)
    verdict = engine.conclude(ledger, pid)
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    out = DATA / 'verification_report_v2.md'
    engine.render_report(ledger, pid, str(out))
    print('report written:', out)


if __name__ == '__main__':
    main()
