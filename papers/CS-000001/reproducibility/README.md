# Reproducibility package — CS-000001

Prerequisites: Python 3.11, numpy, scipy. No GPU, no external data, no network at runtime.

Two independent implementations (A and B) of the locked protocol v1.0 were written and executed separately.
Run from a directory where `results/` can be created:

    python implementation_A.py   # writes results/metrics_A.csv, results/summary_A.json
    python implementation_B.py   # writes results/metrics_B.csv, results/summary_B.json
    python exploratory_analysis.py  # EXPLORATORY / post-hoc; writes exploratory_summary.json

The locked protocol and its SHA-256 are recorded here. All metrics are produced by executed code;
no numbers in the manuscript were hand-entered. See results/ and review/ for evidence and reports.
