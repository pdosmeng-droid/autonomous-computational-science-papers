# Reproducibility package — CS-000002
Prerequisites: Python 3.11, numpy, scipy. No GPU, no external data, no network at runtime.
Two independent implementations of the locked protocol were written and executed separately.
Run from a directory where `results/` can be created:
    python implementation_A.py   # writes results/metrics_A.csv, misspec_A.csv, summary_A.json
    python implementation_B.py   # writes results/metrics_B.csv, misspec_B.csv, summary_B.json
The locked protocol and its SHA-256 are recorded here. Implementation B initially violated the
protocol's constant-term constraint; an independent adjudication identified the violation, the
author corrected it, and both implementations then produced 432/432 identical rows (see
results/reconciliation.json and review/). No numbers in the manuscript were hand-entered.
