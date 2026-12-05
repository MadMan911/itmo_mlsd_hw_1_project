"""Render HW3 figures from committed diagnostics; no raw texts or model download."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.hw3_data import ROOT


def main() -> None:
    out = ROOT / "reports/hw3/figures"
    out.mkdir(exist_ok=True)
    training = json.loads((ROOT / "reports/hw3/training.json").read_text())
    curve = training["learning_curve"]
    plt.figure(figsize=(7, 4))
    for key, label in [("train_log_loss", "Train"), ("validation_log_loss", "Validation")]:
        plt.plot([r["train_groups"] for r in curve], [r[key] for r in curve], "o-", label=label)
    plt.xlabel("Training fact families")
    plt.ylabel("Binary log-loss (unweighted diagnostic)")
    plt.title("Reranker learning curve; C=0.01")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "learning_curve.png", dpi=150)
    plt.close()

    calibration = json.loads((ROOT / "artifacts/hw3/calibration.json").read_text())
    plt.figure(figsize=(7, 4))
    for name in ["B0", "M1"]:
        rs = calibration["models"][name]["curve"]
        plt.plot(
            [r["coverage"] for r in rs], [1 - r["evidence_precision"] for r in rs], "o-", label=name
        )
    plt.xlabel("Coverage on 27 synthetic calibration queries")
    plt.ylabel("Top-1 evidence error rate; NOT answer error")
    plt.title("Calibration proxy, nine fact families")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "risk_coverage.png", dpi=150)
    plt.close()

    result = json.loads((ROOT / "reports/hw3/final_v1/summary.json").read_text())["test"]
    keys = ["hit_at_5", "mrr_at_10", "context_evidence", "citation_present", "coverage"]
    labels = [
        "Evidence\nHit@5",
        "Evidence\nMRR@10",
        "Evidence\nin context",
        "Citation\nsyntax",
        "Answer\ncoverage",
    ]
    x = np.arange(len(keys))
    plt.figure(figsize=(9, 4))
    for offset, name in [(-0.18, "B0"), (0.18, "M1")]:
        plt.bar(x + offset, [result[name][key] for key in keys], width=0.36, label=name)
    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel("Fraction / reciprocal rank")
    plt.title("One held-out synthetic run: 39 questions, 12 fact families")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "test_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
