"""Real HTTP closed/open-loop benchmark, no model stub or response cache."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import subprocess
import time
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.corpus import sha256

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def quantiles(values: list[float]) -> dict[str, float | None]:
    return {f"p{p}": float(np.percentile(values, p)) if values else None for p in [50, 95, 99]}


async def run_point(
    client: httpx.AsyncClient,
    questions: list[dict],
    out: Path,
    label: str,
    repeat: int,
    n: int,
    concurrency: int | None,
    rate: float | None,
) -> dict:
    directory = out / f"{label}_r{repeat}"
    directory.mkdir()
    rng = random.Random(2026 + repeat)
    order = [questions[i % len(questions)] for i in range(n)]
    rng.shuffle(order)
    rows, samples = [], []
    stop = asyncio.Event()
    before = (await client.get("/metrics")).json()
    start = time.monotonic()

    def append_record(name: str, record: dict) -> None:
        with (directory / f"{name}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def monitor() -> None:
        while not stop.is_set():
            tick = time.monotonic()
            try:
                health = await client.get("/health/live")
                elapsed = (time.monotonic() - tick) * 1000
                metrics = (await client.get("/metrics")).json()
                samples.append(
                    {
                        "offset_s": time.monotonic() - start,
                        "health_status": health.status_code,
                        "health_ms": elapsed,
                        **metrics,
                    }
                )
            except (httpx.HTTPError, ValueError) as error:
                samples.append(
                    {"offset_s": time.monotonic() - start, "error": type(error).__name__}
                )
            append_record("metrics", samples[-1])
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), 0.5)

    async def request(i: int, planned: float) -> None:
        q = order[i]
        sent = time.monotonic()
        row = {
            "index": i,
            "question_id": q["id"],
            "kind": q["kind"],
            "chars": len(q["question"]),
            "planned_offset_s": planned - start,
            "send_offset_s": sent - start,
            "launch_delay_ms": (sent - planned) * 1000,
        }
        try:
            response = await client.post("/v1/ask", json={"question": q["question"]})
            ended = time.monotonic()
            try:
                data = response.json()
            except ValueError:
                data = {"reason": "non_json_response"}
            if not isinstance(data, dict):
                data = {"reason": "invalid_response_schema"}
            row.update(
                status=response.status_code,
                action=data.get("action"),
                reason=data.get("reason"),
                request_id=data.get("request_id"),
                version=data.get("version"),
                generated_tokens=data.get("generated_tokens", 0),
                prompt_tokens=data.get("prompt_tokens", 0),
                timings_ms=data.get("timings_ms", {}),
                mlx_peak_gb=data.get("mlx_peak_gb", 0),
                truncated=data.get("truncated", False),
            )
        except httpx.HTTPError as error:
            ended = time.monotonic()
            row.update(status=0, error=type(error).__name__)
        row.update(latency_ms=(ended - sent) * 1000, scheduled_latency_ms=(ended - planned) * 1000)
        rows.append(row)
        append_record("requests", row)

    watching = asyncio.create_task(monitor())
    try:
        if concurrency:
            iterator = iter(range(n))

            async def worker() -> None:
                for i in iterator:
                    await request(i, time.monotonic())

            await asyncio.gather(*(worker() for _ in range(concurrency)))
        else:
            assert rate
            pending = []
            for i in range(n):
                planned = start + i / rate
                await asyncio.sleep(max(0, planned - time.monotonic()))
                pending.append(asyncio.create_task(request(i, planned)))
            await asyncio.gather(*pending)
    finally:
        stop.set()
        await watching
    duration = time.monotonic() - start
    # Do not let a timed-out generation from this point contaminate the next point.
    for _ in range(150):
        after = (await client.get("/metrics")).json()
        if after["occupied"] == 0:
            break
        await asyncio.sleep(0.1)
    else:
        raise RuntimeError("Worker did not drain; preserve this incomplete run")
    generated = [r for r in rows if r["status"] == 200 and r.get("generated_tokens", 0) > 0]
    success = [r for r in rows if r["status"] == 200]
    summary = {
        "label": label,
        "repeat": repeat,
        "requests": n,
        "concurrency": concurrency,
        "target_rps": rate,
        "duration_s": duration,
        "completed_http_rps": len(rows) / duration,
        "observed_arrival_rps": (len(rows) - 1)
        / max(max(r["send_offset_s"] for r in rows) - min(r["send_offset_s"] for r in rows), 1e-9),
        "http_200_rps": len(success) / duration,
        "completed_generation_rps": len(generated) / duration,
        "status_counts": dict(Counter(str(r["status"]) for r in rows)),
        "actions": dict(Counter(r.get("action", "none") for r in rows)),
        "reasons": dict(Counter(r.get("reason", "none") for r in rows)),
        "generation_count": len(generated),
        "generated_latency_ms": quantiles([r["latency_ms"] for r in generated]),
        "all_latency_ms": quantiles([r["latency_ms"] for r in rows]),
        "rejected_latency_ms": quantiles([r["latency_ms"] for r in rows if r["status"] != 200]),
        "max_launch_delay_ms": max(r["launch_delay_ms"] for r in rows),
        "health_latency_ms": quantiles([r["health_ms"] for r in samples if "health_ms" in r]),
        "health_errors": sum(r.get("health_status") != 200 for r in samples),
        "rss_peak_bytes": max((r.get("rss_peak_bytes", 0) for r in samples), default=0),
        "max_observed_waiting": max((r.get("waiting", 0) for r in samples), default=0),
        "before": before,
        "after": after,
    }
    write_json(directory / "summary.json", summary)
    print(
        f"{label} r{repeat}: {summary['status_counts']}, real generations={len(generated)}, "
        f"{duration:.1f}s",
        flush=True,
    )
    if not after["ready"]:
        raise RuntimeError("Worker is not ready after the point; preserve the failed run")
    return summary


async def main_async(args: argparse.Namespace) -> None:
    out = ROOT / "reports/hw4/load" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    questions = [
        json.loads(line)
        for line in (ROOT / "data/evaluation/hw4_load_questions.jsonl").read_text().splitlines()
    ]
    async with httpx.AsyncClient(
        base_url=args.url, timeout=15, limits=httpx.Limits(max_connections=128)
    ) as client:
        ready = await client.get("/health/ready")
        ready.raise_for_status()
        if ready.json()["profile"] != args.profile:
            raise ValueError("Server does not match the explicitly requested profile")
        metadata = {
            "started_utc": datetime.now(UTC).isoformat(),
            "server": ready.json(),
            "server_metrics": (await client.get("/metrics")).json(),
            "url": args.url,
            "os": platform.platform(),
            "python": platform.python_version(),
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "matrix": {
                "closed_concurrency": [1, 2, 4, 8],
                "closed_n": args.closed_n,
                "open_rates": [0.1, 0.2, 0.4],
                "open_n": args.open_n,
                "repeats": args.repeats,
            },
            "seed": 2026,
            "questions_sha256": sha256(
                (ROOT / "data/evaluation/hw4_load_questions.jsonl").read_bytes()
            ),
            "packages": {
                p: version(p)
                for p in [
                    "fastapi",
                    "uvicorn",
                    "httpx",
                    "numpy",
                    "torch",
                    "mlx",
                    "mlx-lm",
                    "sentence-transformers",
                ]
            },
            "model_files_manifest_sha256": sha256(
                (ROOT / "reports/hw3/model_files.json").read_bytes()
            ),
            "cache": "no response or query embedding cache",
            "server_hardware_declared": args.server_hardware,
            "placement": "Client platform above; server hardware/placement is operator-declared",
            "warmup": "three genuine requests excluded from measured points",
            "tail_limit": "small per-repeat N; p95/p99 descriptive, not SLA evidence",
        }
        write_json(out / "configuration.json", metadata)
        for q in questions[:3]:
            (await client.post("/v1/ask", json={"question": q["question"]})).raise_for_status()
        summaries = []
        for repeat in range(1, args.repeats + 1):
            points = [("closed_c" + str(c), c, None, args.closed_n) for c in [1, 2, 4, 8]]
            points += [("open_r" + str(rate), None, rate, args.open_n) for rate in [0.1, 0.2, 0.4]]
            random.Random(42 + repeat).shuffle(points)
            for label, concurrency, rate, n in points:
                summaries.append(
                    await run_point(client, questions, out, label, repeat, n, concurrency, rate)
                )
        write_json(out / "summary.json", summaries)
        write_json(
            out / "completion.json",
            {
                "completed_utc": datetime.now(UTC).isoformat(),
                "points": len(summaries),
                "requests": sum(s["requests"] for s in summaries),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18740")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--profile", choices=["demo", "full"], default="full")
    parser.add_argument("--server-hardware", default="not declared")
    parser.add_argument("--closed-n", type=int, default=40)
    parser.add_argument("--open-n", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.closed_n, args.open_n, args.repeats) < 1:
        raise ValueError("Positive request counts and repeats required")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
