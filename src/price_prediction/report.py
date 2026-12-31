"""Render static HTML EDA report (``reports/index.html``) from ``reports/summary.json`` and PNGs."""

import argparse
import html
import json
from pathlib import Path
from typing import Any


def summarize_prices(prices: Any) -> dict[str, Any]:
    """Compute readable price percentiles, spread, and IQR outlier bounds."""
    import numpy as np

    arr = np.asarray(prices, dtype=np.float64)
    q25, med, q75, p95, p99 = np.percentile(arr, [25, 50, 75, 95, 99])
    iqr = q75 - q25
    high_fence = q75 + 1.5 * iqr
    outliers = int(np.sum(arr > high_fence))
    return {
        "count": int(len(arr)), "min": round(float(arr.min()), 2), "p25": round(float(q25), 2),
        "median": round(float(med), 2), "mean": round(float(arr.mean()), 2), "p75": round(float(q75), 2),
        "p95": round(float(p95), 2), "p99": round(float(p99), 2), "max": round(float(arr.max()), 2),
        "std": round(float(arr.std()), 2), "iqr": round(float(iqr), 2),
        "outlier_low": round(float(max(0.0, q25 - 1.5 * iqr)), 2),
        "outlier_high": round(float(high_fence), 2),
        "outlier_count": outliers, "outlier_pct": round(100.0 * outliers / len(arr), 2),
    }


def render_html(summary: dict[str, Any], figures: list[str], source_label: str) -> str:
    """Render a clean, modern HTML dashboard for the EDA summary and figures."""
    ps, ts = summary["price_stats"], summary["text_length_stats"]
    hi = summary["highest_item"] or {"title": "N/A", "price": 0}
    lo = summary["lowest_item"] or {"title": "N/A", "price": 0}
    cap = summary.get("viz_price_cap", 5000)

    bin_rows = "\n".join(
        f"<tr><td>{html.escape(str(r['length_bin']))}</td><td>{r['count']:,}</td>"
        f"<td>${r['mean']:,.2f}</td><td>${r['median']:,.2f}</td>"
        f"<td>${r['min']:,.2f}</td><td>${r['max']:,.2f}</td></tr>"
        for r in summary["price_by_length_bin"]
    )
    fig_cards = "\n".join(
        f'<div class="card"><img src="figures/{html.escape(f)}" alt="{html.escape(f)}" loading="lazy"></div>'
        for f in figures
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PriceScribe: EDA Report</title>
  <style>
    :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --accent:#6366f1; --teal:#14b8a6; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1120px; margin:0 auto; padding:2rem 1.25rem 4rem; }}
    header {{ margin-bottom:2rem; border-bottom:1px solid var(--border); padding-bottom:1rem; }}
    h1 {{ margin:0 0 .35rem; font-size:1.85rem; }}
    .badge {{ display:inline-block; background:rgba(99,102,241,.18); color:#a5b4fc; border:1px solid rgba(99,102,241,.4); padding:.2rem .6rem; border-radius:999px; font-size:.78rem; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; margin:1.5rem 0; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1rem 1.15rem; }}
    .kpi .label {{ color:var(--muted); font-size:.82rem; }}
    .kpi .value {{ font-size:1.5rem; font-weight:700; margin-top:.2rem; color:#f9fafb; }}
    .kpi .sub {{ font-size:.78rem; color:var(--teal); margin-top:.15rem; }}
    h2 {{ margin:2.2rem 0 .9rem; font-size:1.25rem; border-left:3px solid var(--accent); padding-left:.65rem; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1rem; margin-bottom:1rem; overflow-x:auto; }}
    .card img {{ width:100%; height:auto; border-radius:8px; display:block; background:#fff; }}
    table {{ width:100%; border-collapse:collapse; font-size:.92rem; }}
    th, td {{ text-align:left; padding:.6rem .75rem; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; }}
    .muted {{ color:var(--muted); font-size:.88rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <span class="badge">{html.escape(source_label)}</span>
      <h1>PriceScribe: Exploratory Data Analysis</h1>
      <p class="muted">Amazon Reviews 2023 (<code>raw_meta_Electronics</code>) | Visualizations capped at ${cap:,}</p>
    </header>

    <section class="grid">
      <div class="kpi"><div class="label">Total Raw Records</div><div class="value">{summary['total_rows']:,}</div><div class="sub">{summary['valid_price_rows']:,} valid prices</div></div>
      <div class="kpi"><div class="label">Mean Price</div><div class="value">${ps['mean']:,.2f}</div><div class="sub">Median: ${ps['median']:,.2f}</div></div>
      <div class="kpi"><div class="label">Highest Price</div><div class="value">${hi['price']:,.2f}</div><div class="sub">{html.escape(hi['title'][:52])}</div></div>
      <div class="kpi"><div class="label">Lowest Price</div><div class="value">${lo['price']:,.2f}</div><div class="sub">{html.escape(lo['title'][:52])}</div></div>
      <div class="kpi"><div class="label">Outliers (IQR)</div><div class="value">{ps['outlier_count']:,}</div><div class="sub">{ps['outlier_pct']}% (&gt; ${ps['outlier_high']:,.2f})</div></div>
      <div class="kpi"><div class="label">Median Text Length</div><div class="value">{ts['median']:,.0f}</div><div class="sub">chars (mean {ts['mean']:,.1f})</div></div>
    </section>

    <h2>Data Quality Summary</h2>
    <div class="card">
      <table>
        <thead><tr><th>Check</th><th>Count</th><th>% of Raw</th></tr></thead>
        <tbody>
          <tr><td><strong>Valid priced items</strong></td><td><strong>{summary['valid_price_rows']:,}</strong></td><td><strong>{100*summary['valid_price_rows']/summary['total_rows']:.1f}%</strong></td></tr>
          <tr><td>Null / N/A prices</td><td>{summary['null_prices']:,}</td><td>{100*summary['null_prices']/summary['total_rows']:.1f}%</td></tr>
          <tr><td>Zero prices ($0.00)</td><td>{summary['zero_prices']:,}</td><td>{100*summary['zero_prices']/summary['total_rows']:.3f}%</td></tr>
          <tr><td>Negative prices</td><td>{summary['negative_prices']:,}</td><td>{100*summary['negative_prices']/summary['total_rows']:.3f}%</td></tr>
          <tr><td>Above ${cap:,} (excluded from charts)</td><td>{summary.get('above_cap_count', 0):,}</td><td>{100*summary.get('above_cap_count', 0)/summary['total_rows']:.3f}%</td></tr>
          <tr><td>Duplicate titles</td><td>{summary['duplicate_titles']:,}</td><td>{100*summary['duplicate_titles']/summary['total_rows']:.1f}%</td></tr>
          <tr><td>Null text records</td><td>{summary['null_text']:,}</td><td>{100*summary['null_text']/summary['total_rows']:.3f}%</td></tr>
          <tr><td>Empty text records (0 chars)</td><td>{summary['empty_text']:,}</td><td>{100*summary['empty_text']/summary['total_rows']:.3f}%</td></tr>
        </tbody>
      </table>
      <p class="muted" style="margin-top:.85rem;">{html.escape(summary.get('missing_price_note', 'Missing prices in Amazon Reviews 2023 are mainly literal "None" values from older, discontinued, or unavailable listings at scrape time.'))}</p>
    </div>

    <h2>Price Range by Text Length Quartile</h2>
    <div class="card">
      <table>
        <thead><tr><th>Text Length Range (chars)</th><th>Count</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th></tr></thead>
        <tbody>{bin_rows}</tbody>
      </table>
    </div>

    <h2>Visualizations (capped at ${cap:,})</h2>
    {fig_cards}
  </div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render reports/index.html from summary.json and figures.")
    parser.add_argument("--summary", type=Path, default=Path("reports/summary.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    if not args.summary.exists():
        raise SystemExit(f"Missing {args.summary}. Run notebooks/01_eda.ipynb first.")

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    fig_dir = args.out_dir / "figures"
    figures = sorted(p.name for p in fig_dir.glob("*.png")) if fig_dir.exists() else []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "index.html").write_text(
        render_html(summary, figures, source_label="Full Dataset: raw_meta_Electronics"),
        encoding="utf-8",
    )
    print(f"Generated {args.out_dir / 'index.html'} with {len(figures)} figures.")


if __name__ == "__main__":
    main()
