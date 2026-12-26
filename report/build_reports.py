"""Rebuild figures and both PDFs.

    python report/build_reports.py --name "Your Name" --id 1234567
"""
import argparse

import figures
import problem1
import technical_report

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="")
    ap.add_argument("--id", default="")
    a = ap.parse_args()
    figures.FIG.mkdir(parents=True, exist_ok=True)
    for draw in (figures.q_learning, figures.architecture, figures.model_comparison, figures.latency):
        draw()
    problem1.main(a.name, a.id)
    technical_report.main(a.name, a.id)
