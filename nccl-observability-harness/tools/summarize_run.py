#!/usr/bin/env python3
"""
summarize_run.py — NCCL/DDP Run 结果汇总工具

读取 runs/<run_id>/metrics.jsonl，输出训练统计摘要。

用法：
    python tools/summarize_run.py runs/<run_id>
    python tools/summarize_run.py runs/<run_id> --json    # JSON 格式输出
    python tools/summarize_run.py runs/<run_id> --all      # 输出所有 metrics
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional


def _load_metrics(metrics_path: Path) -> list[dict]:
    """Load metrics.jsonl, returning list of per-step records."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {metrics_path}\n"
            f"  This usually means the run hasn't completed or the workload "
            f"  failed before writing any metrics.\n"
            f"  Check: cat {metrics_path.parent / 'stderr.log'}"
        )

    records = []
    with open(metrics_path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Warning: skipping malformed line {line_num}: {e}",
                      file=sys.stderr)
    return records


def _percentile(values: list[float], p: float) -> float:
    """Compute percentile using linear interpolation."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = k - f
    if f + 1 < len(sorted_vals):
        return sorted_vals[f] + c * (sorted_vals[f + 1] - sorted_vals[f])
    return sorted_vals[f]


def _format_time(ms: float) -> str:
    """Human-readable time formatting."""
    if ms < 1:
        return f"{ms*1000:.1f} µs"
    elif ms < 1000:
        return f"{ms:.2f} ms"
    elif ms < 60000:
        return f"{ms/1000:.2f} s"
    else:
        return f"{ms/60000:.2f} min"


def _format_memory(mb: float) -> str:
    """Human-readable memory formatting."""
    if mb < 1024:
        return f"{mb:.0f} MiB"
    return f"{mb/1024:.2f} GiB"


def summarize(metrics_path: Path, output_json: bool = False, show_all: bool = False):
    """Compute and display summary statistics."""
    records = _load_metrics(metrics_path)

    if not records:
        print("No metrics records found. The run may have been empty.")
        return

    total_steps = len(records)

    # Extract times
    forward_ms = [r["forward_ms"] for r in records]
    backward_ms = [r["backward_ms"] for r in records]
    optimizer_ms = [r["optimizer_ms"] for r in records]
    total_ms = [r["total_ms"] for r in records]
    losses = [r["loss"] for r in records]
    mem_mb = [r.get("cuda_memory_allocated_mb", 0) for r in records]

    # Compute statistics
    avg_forward = sum(forward_ms) / total_steps
    avg_backward = sum(backward_ms) / total_steps
    avg_optimizer = sum(optimizer_ms) / total_steps
    avg_total = sum(total_ms) / total_steps
    p50_total = _percentile(total_ms, 50)
    p90_total = _percentile(total_ms, 90)
    p95_total = _percentile(total_ms, 95)
    max_total = max(total_ms)
    max_mem = max(mem_mb) if mem_mb else 0
    total_runtime_ms = sum(total_ms)

    # Loss
    first_loss = losses[0] if losses else 0
    last_loss = losses[-1] if losses else 0

    if output_json:
        result = {
            "run_dir": str(metrics_path.parent),
            "total_steps": total_steps,
            "step_times": {
                "avg_ms": round(avg_total, 3),
                "p50_ms": round(p50_total, 3),
                "p90_ms": round(p90_total, 3),
                "p95_ms": round(p95_total, 3),
                "max_ms": round(max_total, 3),
            },
            "forward_avg_ms": round(avg_forward, 3),
            "backward_avg_ms": round(avg_backward, 3),
            "optimizer_avg_ms": round(avg_optimizer, 3),
            "max_cuda_memory_mb": round(max_mem, 2),
            "total_runtime_ms": round(total_runtime_ms, 3),
            "loss": {
                "initial": round(first_loss, 6),
                "final": round(last_loss, 6),
                "delta": round(first_loss - last_loss, 6),
            },
        }
        print(json.dumps(result, indent=2))
        return

    # ---- Pretty-print -------------------------------------------------------
    print()
    print("=" * 54)
    print("  NCCL/DDP Run Summary")
    print("=" * 54)
    print(f"  Run dir:         {metrics_path.parent}")
    print(f"  Total steps:     {total_steps}")
    print("-" * 54)
    print(f"  Step time (avg): {_format_time(avg_total)}")
    print(f"  Step time (p50): {_format_time(p50_total)}")
    print(f"  Step time (p90): {_format_time(p90_total)}")
    print(f"  Step time (p95): {_format_time(p95_total)}")
    print(f"  Step time (max): {_format_time(max_total)}")
    print("-" * 54)
    print(f"  Forward  (avg):  {_format_time(avg_forward)}")
    print(f"  Backward (avg):  {_format_time(avg_backward)}")
    print(f"  Optimizer(avg):  {_format_time(avg_optimizer)}")
    print("-" * 54)
    print(f"  Max CUDA memory: {_format_memory(max_mem)}")
    print(f"  Total runtime:   {_format_time(total_runtime_ms)}")
    print("-" * 54)
    print(f"  Loss (initial):  {first_loss:.4f}")
    print(f"  Loss (final):    {last_loss:.4f}")
    print(f"  Loss (delta):    {(first_loss - last_loss):.4f}")
    print("=" * 54)

    # Breakdown percentages
    if avg_total > 0:
        fwd_pct = avg_forward / avg_total * 100
        bwd_pct = avg_backward / avg_total * 100
        opt_pct = avg_optimizer / avg_total * 100
        print(f"  Breakdown:       fwd {fwd_pct:.0f}% / bwd {bwd_pct:.0f}% / opt {opt_pct:.0f}%")
        print("=" * 54)

    if show_all:
        print()
        print("  Per-step metrics:")
        print("  " + "-" * 52)
        print(f"  {'step':>5s} {'loss':>8s} {'fwd':>9s} {'bwd':>9s} {'opt':>9s} {'total':>9s} {'mem':>8s}")
        print("  " + "-" * 52)
        for r in records:
            print(
                f"  {r['step']:5d} "
                f"{r['loss']:8.4f} "
                f"{_format_time(r['forward_ms']):>9s} "
                f"{_format_time(r['backward_ms']):>9s} "
                f"{_format_time(r['optimizer_ms']):>9s} "
                f"{_format_time(r['total_ms']):>9s} "
                f"{_format_memory(r.get('cuda_memory_allocated_mb', 0)):>8s}"
            )
        print("  " + "-" * 52)

    print()


def list_runs(runs_dir: Path):
    """List all available runs with basic metadata."""
    if not runs_dir.exists():
        print(f"No runs directory found at {runs_dir}")
        return

    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name != ".gitkeep"],
        reverse=True,
    )

    if not run_dirs:
        print("No runs found.")
        return

    print()
    print(f"{'Run ID':<42s} {'Steps':>6s} {'Status':>10s}")
    print("-" * 60)
    for d in run_dirs:
        metrics_file = d / "metrics.jsonl"
        if metrics_file.exists():
            try:
                records = _load_metrics(metrics_file)
                steps = str(len(records))
                status = "complete" if records else "empty"
            except Exception:
                steps = "?"
                status = "error"
        else:
            steps = "-"
            # Check if stderr indicates failure
            stderr = d / "stderr.log"
            if stderr.exists() and stderr.stat().st_size > 0:
                status = "failed"
            else:
                status = "no metrics"

        print(f"  {d.name:<40s} {steps:>6s} {status:>10s}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Summarize NCCL/DDP experiment run results"
    )
    parser.add_argument(
        "run_dir",
        type=str,
        nargs="?",
        help="Path to run directory (e.g., runs/20250101_120000_local_quick)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output summary as JSON",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Print all per-step metrics",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all runs instead of summarizing one",
    )
    args = parser.parse_args()

    # Default runs directory
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    runs_dir = project_root / "runs"

    if args.list:
        list_runs(runs_dir)
        return

    if not args.run_dir:
        # If no run_dir given, list runs and suggest one
        list_runs(runs_dir)
        print("Usage: python tools/summarize_run.py runs/<run_id>")
        print("       python tools/summarize_run.py --list")
        return

    metrics_path = Path(args.run_dir)
    if metrics_path.is_dir():
        metrics_path = metrics_path / "metrics.jsonl"

    if not metrics_path.exists():
        print(f"Error: metrics.jsonl not found at {metrics_path}")
        print(f"  Run: python tools/summarize_run.py --list to see available runs")
        sys.exit(1)

    summarize(metrics_path, output_json=args.json, show_all=args.all)


if __name__ == "__main__":
    main()
