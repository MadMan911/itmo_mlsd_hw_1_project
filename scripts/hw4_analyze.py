"""Aggregate all real-load repeats and draw figures from saved HTTP observations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def quantile(rows: list[dict], key: str, p: float) -> float | None:
    values = [r[key] for r in rows]
    return float(np.percentile(values, p)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="m2_full_v1")
    args = parser.parse_args()
    directory = ROOT / "reports/hw4/load" / args.run_id
    completed = json.loads((directory / "completion.json").read_text())
    summaries = json.loads((directory / "summary.json").read_text())
    if len(summaries) != completed["points"]:
        raise ValueError("Incomplete run")
    aggregate = []
    all_requests = []
    all_samples = []
    for label in sorted({s["label"] for s in summaries}):
        points = [s for s in summaries if s["label"] == label]
        rows = []
        samples = []
        for s in points:
            rows += load_jsonl(directory / f"{label}_r{s['repeat']}" / "requests.jsonl")
            samples += load_jsonl(directory / f"{label}_r{s['repeat']}" / "metrics.jsonl")
        generated = [r for r in rows if r["status"] == 200 and r.get("generated_tokens", 0) > 0]
        errors = [r for r in rows if r["status"] != 200]
        row = {
            "label": label,
            "repeats": len(points),
            "n": len(rows),
            "generation_count": len(generated),
            "status_counts": dict(Counter(str(r["status"]) for r in rows)),
            "action_counts": dict(Counter(r.get("action", "none") for r in rows)),
            "generated_p50_ms": quantile(generated, "latency_ms", 50),
            "generated_p95_ms": quantile(generated, "latency_ms", 95),
            "generated_p99_ms": quantile(generated, "latency_ms", 99),
            "error_p95_ms": quantile(errors, "latency_ms", 95),
            "non_200_fraction": len(errors) / len(rows),
            "generation_rps_mean": float(np.mean([s["completed_generation_rps"] for s in points])),
            "generation_rps_sd": (
                float(np.std([s["completed_generation_rps"] for s in points], ddof=1))
                if len(points) > 1
                else None
            ),
            "http_rps_mean": float(np.mean([s["completed_http_rps"] for s in points])),
            "observed_arrival_rps_mean": float(
                np.mean([s["observed_arrival_rps"] for s in points])
            ),
            "health_p95_ms": quantile([s for s in samples if "health_ms" in s], "health_ms", 95),
            "health_errors": sum(s.get("health_status") != 200 for s in samples),
            "rss_peak_bytes": max(s.get("rss_peak_bytes", 0) for s in samples),
            "max_waiting": max(s.get("waiting", 0) for s in samples),
        }
        aggregate.append(row)
        all_requests += rows
        all_samples += samples
    if len(all_requests) != completed["requests"]:
        raise ValueError("Missing request observations")
    report = {
        "run_id": args.run_id,
        "requests": len(all_requests),
        "points": len(summaries),
        "repeats_per_profile": len({s["repeat"] for s in summaries}),
        "profiles": aggregate,
        "overall_status_counts": dict(Counter(str(r["status"]) for r in all_requests)),
        "completed_generations": sum(
            r["status"] == 200 and r.get("generated_tokens", 0) > 0 for r in all_requests
        ),
        "health_samples": len(all_samples),
        "health_errors": sum(s.get("health_status") != 200 for s in all_samples),
        "max_rss_peak_bytes": max(s.get("rss_peak_bytes", 0) for s in all_samples),
        "mlx_peak_gb": max(r.get("mlx_peak_gb", 0) for r in all_requests),
        "method": "pooled request quantiles; throughput mean/SD across temporal repeats",
        "limits": "same host, synthetic mix, small N; no quality/availability or 50 RPS claim",
    }
    (directory / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")
    figures = ROOT / "reports/hw4/figures" / args.run_id
    figures.mkdir(parents=True, exist_ok=True)
    for mode, values in [("closed", [1, 2, 4, 8]), ("open", [0.1, 0.2, 0.4])]:
        prefix = "closed_c" if mode == "closed" else "open_r"
        rows = [next(r for r in aggregate if r["label"] == prefix + str(v)) for v in values]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        positions = np.arange(len(rows))
        for p in [50, 95]:
            axes[0].plot(
                positions,
                [(r[f"generated_p{p}_ms"] or np.nan) / 1000 for r in rows],
                "o-",
                label=f"p{p} completed generation",
            )
        axes[0].axhline(10, color="red", linestyle="--", label="10 s target")
        axes[0].set_ylabel("Client latency, s; excludes rejects")
        axes[0].legend(fontsize=8)
        axes[1].errorbar(
            positions,
            [r["generation_rps_mean"] for r in rows],
            yerr=[r["generation_rps_sd"] or 0 for r in rows],
            fmt="o-",
            capsize=4,
        )
        axes[1].set_ylabel("Completed LLM requests/s, mean +/- SD")
        bottom = np.zeros(len(rows))
        for status, color in [("200", "#2a9d8f"), ("429", "#f4a261"), ("504", "#e76f51")]:
            heights = np.array([r["status_counts"].get(status, 0) / r["n"] for r in rows])
            axes[2].bar(positions, heights, bottom=bottom, label=status, color=color)
            bottom += heights
        axes[2].set_ylabel("Fraction of all HTTP requests")
        axes[2].legend(title="HTTP", fontsize=8)
        for ax in axes:
            ax.set_xticks(positions, [str(v) for v in values])
            ax.set_xlabel("Client concurrency" if mode == "closed" else "Offered requests/s")
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(
            f"Real E5 + Qwen, {mode}: repeats={report['repeats_per_profile']}; "
            "HTTP 200 includes routing refusals"
        )
        fig.tight_layout()
        fig.savefig(figures / f"{mode}.png", dpi=150)
        plt.close(fig)
    samples = load_jsonl(directory / "open_r0.4_r1/metrics.jsonl")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    valid = [r for r in samples if "active" in r]
    x = [r["offset_s"] for r in valid]
    axes[0].step(x, [r["waiting"] for r in valid], where="post", label="Waiting")
    axes[0].step(x, [r["active"] for r in valid], where="post", label="Active")
    axes[0].axhline(3, color="red", linestyle="--", label="Waiting limit")
    axes[0].set_ylabel("Requests")
    axes[0].legend()
    axes[1].plot(x, [r["rss_bytes"] / 1e6 for r in valid], label="Sampled resident RSS")
    axes[1].plot(x, [r["rss_peak_bytes"] / 1e6 for r in valid], label="Process RSS high-water mark")
    axes[1].set_ylabel("MB; MLX memory is reported separately")
    axes[1].set_xlabel("Seconds from point start")
    axes[1].legend()
    fig.suptitle("Actual queue and memory trace: open loop 0.4 requests/s, repeat 1")
    fig.tight_layout()
    fig.savefig(figures / "queue_memory.png", dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k != "profiles"}, indent=2))


if __name__ == "__main__":
    main()
