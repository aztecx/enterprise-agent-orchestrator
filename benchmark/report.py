"""Generate Markdown and PNG comparisons from benchmark result JSON files."""
import argparse
import glob
import json
from pathlib import Path
from typing import Any

# Blended gpt-4o-mini rate: ~90% input ($0.15/1M) + ~10% output ($0.60/1M) = $0.195 -> $0.20/1M.
BLENDED_USD_PER_1M_TOKENS = 0.20

PREFERRED_CATEGORY_ORDER = [
    "single_tool_lookup",
    "cross_service_workflow",
    "multi_turn_ambiguous",
    "adversarial_distractor",
    "safety_edge",
]


def _summarize(record: dict[str, Any]) -> dict[str, Any]:
    rows = record.get("rows", [])
    n_rows = len(rows)
    mean_precision = (
        sum(float(r.get("precision", 0.0)) for r in rows) / n_rows if n_rows else 0.0
    )
    mean_recall = (
        sum(float(r.get("recall", 0.0)) for r in rows) / n_rows if n_rows else 0.0
    )
    avg_tokens = (
        sum(float(r.get("tokens") or 0.0) for r in rows) / n_rows if n_rows else 0.0
    )
    est_cost_1k = (avg_tokens * 1000.0 / 1_000_000.0) * BLENDED_USD_PER_1M_TOKENS
    errors = sum(1 for r in rows if r.get("error"))

    cat_scores: dict[str, list[float]] = {}
    for r in rows:
        cat = r.get("category")
        if cat is not None:
            cat_scores.setdefault(cat, []).append(float(r.get("f1", 0.0)))

    category_f1 = {cat: sum(vals) / len(vals) for cat, vals in cat_scores.items()}
    category_counts = {cat: len(vals) for cat, vals in cat_scores.items()}

    return {
        "strategy_name": record.get("strategy_name", "unknown"),
        "cases": int(record.get("cases", n_rows)),
        "mean_f1": float(record.get("mean_f1", 0.0)),
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "avg_tokens": avg_tokens,
        "est_cost_1k": est_cost_1k,
        "p50_latency_ms": float(record.get("p50_latency_ms", 0.0)),
        "p95_latency_ms": float(record.get("p95_latency_ms", 0.0)),
        "errors": errors,
        "category_f1": category_f1,
        "category_counts": category_counts,
        "rows": rows,
    }


def _ordered_categories(summaries: list[dict[str, Any]]) -> list[str]:
    found = {cat for s in summaries for cat in s["category_f1"]}
    ordered = [c for c in PREFERRED_CATEGORY_ORDER if c in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def _compute_pareto_frontier(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return non-dominated points (lower X = tokens, higher Y = F1) sorted by X."""
    sorted_pts = sorted(points, key=lambda pt: (pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in sorted_pts:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def _annotate_scatter(
    ax: Any,
    xs: list[float],
    ys: list[float],
    labels: list[str],
) -> None:
    """Place non-overlapping point annotations by scoring candidate offsets against placed boxes."""
    if not xs:
        return
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1.0
    y_span = (y_max - y_min) or 1.0

    # Approximate normalized box size of a label in plot coordinates.
    norm_pts = [((x - x_min) / x_span, (y - y_min) / y_span) for x, y in zip(xs, ys)]
    placed_boxes: list[tuple[float, float, float, float]] = []

    candidate_offsets = [
        (12, 14),
        (-78, 18),
        (14, -22),
        (-82, -22),
        (14, 34),
        (-82, 34),
        (14, -38),
    ]

    order = sorted(range(len(xs)), key=lambda i: (-ys[i], xs[i]))
    for idx in order:
        x, y = xs[idx], ys[idx]
        nx, ny = norm_pts[idx]
        label = labels[idx]
        box_w = max(0.11, 0.014 * len(label))
        box_h = 0.085

        best_offset = candidate_offsets[0]
        best_penalty = float("inf")
        for dx, dy in candidate_offsets:
            # Convert offset points (~500pt plot width, ~280pt plot height) into normalized coords.
            lx = nx + dx / 500.0
            ly = ny + dy / 280.0
            cand = (lx, ly, lx + box_w, ly + box_h)

            penalty = 0.0
            # Penalize clipping near the right or left border.
            if cand[2] > 1.08:
                penalty += 100.0
            if cand[0] < -0.10:
                penalty += 100.0

            # Penalize overlap with previously placed labels.
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(cand[2], bx1) - max(cand[0], bx0))
                oy = max(0.0, min(cand[3], by1) - max(cand[1], by0))
                if ox > 0 and oy > 0:
                    penalty += 50.0 * ox * oy + 10.0

            # Penalize covering any data point.
            for px, py in norm_pts:
                if cand[0] - 0.02 <= px <= cand[2] + 0.02 and cand[1] - 0.02 <= py <= cand[3] + 0.02:
                    penalty += 20.0

            if penalty < best_penalty:
                best_penalty = penalty
                best_offset = (dx, dy)
                if penalty == 0.0:
                    break

        dx, dy = best_offset
        lx = nx + dx / 500.0
        ly = ny + dy / 280.0
        placed_boxes.append((lx, ly, lx + box_w, ly + box_h))

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.8},
        )


def generate(results_dir: str, output: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(glob.glob(str(Path(results_dir) / "*.json")))
    raw_data = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in paths
        if "mock_dummy" not in Path(p).name
    ]
    summaries = sorted(
        (_summarize(d) for d in raw_data),
        key=lambda s: (-s["mean_f1"], s["strategy_name"]),
    )

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Tool Routing Benchmark Comparison",
        "",
        "| Strategy | Mean F1 | Mean Precision | Mean Recall | Avg Tokens | Est. Cost / 1k Queries | P50 Latency (ms) | P95 Latency (ms) | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['strategy_name']} "
            f"| {s['mean_f1']:.3f} "
            f"| {s['mean_precision']:.3f} "
            f"| {s['mean_recall']:.3f} "
            f"| {s['avg_tokens']:,.1f} "
            f"| ${s['est_cost_1k']:.2f} "
            f"| {s['p50_latency_ms']:,.1f} "
            f"| {s['p95_latency_ms']:,.1f} "
            f"| {s['errors']} |"
        )

    lines.extend(
        [
            "",
            (
                f"> *Est. Cost / 1k Queries uses a blended `gpt-4o-mini` rate of "
                f"${BLENDED_USD_PER_1M_TOKENS:.2f} per 1M total tokens "
                f"(~90% input at $0.15/1M, ~10% output at $0.60/1M).*"
            ),
        ]
    )

    categories = _ordered_categories(summaries)
    if categories and summaries:
        strat_headers = " | ".join(s["strategy_name"] for s in summaries)
        align = "|---|---:|" + "---:|" * len(summaries)
        lines.extend(
            [
                "",
                "## Per-Category Mean F1 Breakdown",
                "",
                f"| Category | Cases | {strat_headers} |",
                align,
            ]
        )
        for cat in categories:
            cat_count = max(
                (s["category_counts"].get(cat, 0) for s in summaries), default=0
            )
            vals = [s["category_f1"].get(cat, 0.0) for s in summaries]
            best = max(round(v, 3) for v in vals) if vals else 0.0
            formatted_cells = []
            for v in vals:
                cell = f"{v:.3f}"
                if best > 0 and round(v, 3) == best:
                    cell = f"**{cell}**"
                formatted_cells.append(cell)
            lines.append(f"| `{cat}` | {cat_count} | " + " | ".join(formatted_cells) + " |")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    charts = out.parent / "charts"
    charts.mkdir(exist_ok=True)
    labels = [s["strategy_name"] for s in summaries]

    # 1. Accuracy vs Latency
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if summaries:
        xs = [s["p50_latency_ms"] for s in summaries]
        ys = [s["mean_f1"] for s in summaries]
        ax.scatter(xs, ys, s=70, zorder=3)
        _annotate_scatter(ax, xs, ys, labels)
        ax.set_ylim(0, min(1.05, max(ys) + 0.15))
    ax.set_xlabel("P50 Latency (ms)")
    ax.set_ylabel("Mean F1")
    ax.set_title("Accuracy vs. P50 Latency")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts / "accuracy_vs_latency.png", dpi=140)
    plt.close(fig)

    # 2. Tokens per Query
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if summaries:
        ax.bar(labels, [s["avg_tokens"] for s in summaries], color="#4C78A8")
        ax.tick_params(axis="x", rotation=15)
    ax.set_ylabel("Avg Tokens / Query")
    ax.set_title("Average Tokens per Query")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts / "tokens_per_query.png", dpi=140)
    plt.close(fig)

    # 3. Category Pass Rate (Grouped Bar Chart)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if categories and summaries:
        n_strat = len(summaries)
        width = 0.8 / n_strat
        xs = list(range(len(categories)))
        for idx, s in enumerate(summaries):
            means = [s["category_f1"].get(c, 0.0) for c in categories]
            positions = [x - 0.4 + width * (idx + 0.5) for x in xs]
            ax.bar(positions, means, width=width, label=s["strategy_name"])
        ax.set_xticks(xs)
        ax.set_xticklabels(categories, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=True, fontsize=8.5)
    ax.set_ylabel("Mean F1")
    ax.set_title("Category Pass Rate (Mean F1)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts / "category_pass_rate.png", dpi=140)
    plt.close(fig)

    # 4. Pareto Chart: Mean F1 vs Avg Tokens
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if summaries:
        xs = [s["avg_tokens"] for s in summaries]
        ys = [s["mean_f1"] for s in summaries]
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        colors = [palette[i % len(palette)] for i in range(len(summaries))]
        ax.scatter(xs, ys, s=90, c=colors, edgecolors="white", linewidths=1.0, zorder=4)

        if len(summaries) >= 2:
            frontier = _compute_pareto_frontier(list(zip(xs, ys)))
            if len(frontier) >= 2:
                ax.plot(
                    [pt[0] for pt in frontier],
                    [pt[1] for pt in frontier],
                    linestyle="--",
                    color="#444444",
                    linewidth=1.2,
                    alpha=0.75,
                    label="Pareto frontier",
                    zorder=3,
                )
                ax.legend(loc="lower right", frameon=True, fontsize=9)

        _annotate_scatter(ax, xs, ys, labels)
        x_pad = max((max(xs) - min(xs)) * 0.12, 1000.0)
        ax.set_xlim(max(0.0, min(xs) - x_pad), max(xs) + x_pad)
        ax.set_ylim(max(0.0, min(ys) - 0.08), min(1.05, max(ys) + 0.12))
    ax.set_xlabel("Average Tokens per Query (Cost Proxy)")
    ax.set_ylabel("Mean F1 (Tool Selection Accuracy)")
    ax.set_title("Pareto Frontier: Mean F1 vs. Average Tokens")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts / "pareto_f1_vs_tokens.png", dpi=150)
    plt.close(fig)

    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--output", default="results/report.md")
    a = ap.parse_args()
    print(generate(a.results_dir, a.output))
