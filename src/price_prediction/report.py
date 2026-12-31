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
    """Render a clean light-mode HTML dashboard inspired by Metabase."""
    ps, ts = summary["price_stats"], summary["text_length_stats"]
    hi = summary["highest_item"] or {"title": "N/A", "price": 0}
    lo = summary["lowest_item"] or {"title": "N/A", "price": 0}
    cap = summary.get("viz_price_cap", 5000)
    total = summary["total_rows"]
    valid = summary["valid_price_rows"]
    null_pct = 100 * summary["null_prices"] / total
    dataset_url = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
    note = summary.get(
        "missing_price_note",
        'Missing prices in Amazon Reviews 2023 are mainly literal "None" values from older, discontinued, or unavailable listings at scrape time.',
    )

    bin_rows = "\n".join(
        f"<tr><td>{html.escape(str(r['length_bin']))}</td><td>{r['count']:,}</td>"
        f"<td>${r['mean']:,.2f}</td><td>${r['median']:,.2f}</td>"
        f"<td>${r['min']:,.2f}</td><td>${r['max']:,.2f}</td></tr>"
        for r in summary["price_by_length_bin"]
    )
    fig_titles = {
        "price_distribution.png": f"Price distribution (<= $1,000 focus & <= ${cap:,} cap)",
        "price_outliers_boxplot.png": f"Price outliers & IQR fences (<= ${cap:,})",
        "price_vs_text_length.png": f"Price vs. text length (<= ${cap:,})",
        "data_quality_summary.png": "Valid prices & data quality summary",
    }
    fig_cards = "\n".join(
        f'<div class="card"><div class="card-head"><span>{html.escape(fig_titles.get(f, f))}</span><span class="dots">···</span></div>'
        f'<img src="figures/{html.escape(f)}" alt="{html.escape(f)}" loading="lazy"></div>'
        for f in figures
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PriceScribe: Data Science Dashboard</title>
  <style>
    :root {{ --bg:#f3f5f7; --card:#ffffff; --border:#e5e7eb; --text:#1f2937; --muted:#6b7280; --blue:#509ee3; --red:#ef4444; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Lato,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); font-size:14px; line-height:1.5; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:1.25rem 1.5rem 3rem; }}
    .topbar {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.75rem; }}
    .topbar h1 {{ margin:0; font-size:1.35rem; font-weight:700; color:#111827; }}
    .dataset-pill {{ display:inline-flex; align-items:center; gap:.5rem; background:var(--card); border:1px solid var(--border); border-radius:6px; padding:.4rem .8rem; font-size:.82rem; color:var(--muted); text-decoration:none; }}
    .dataset-pill strong {{ color:#1f2937; font-weight:700; }}
    .dataset-pill:hover {{ border-color:var(--blue); color:var(--blue); }}
    .filters {{ display:flex; flex-wrap:wrap; gap:.5rem; margin-bottom:1.25rem; }}
    .chip {{ background:var(--card); border:1px solid var(--border); border-radius:6px; padding:.28rem .65rem; font-size:.78rem; color:#4b5563; }}
    .chip b {{ color:#111827; font-weight:600; }}
    h2 {{ margin:1.35rem 0 .65rem; font-size:1.05rem; font-weight:700; color:#1f2937; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:.75rem; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:.85rem .9rem 1rem; text-align:center; }}
    .kpi .top {{ display:flex; justify-content:space-between; align-items:center; font-size:.76rem; color:var(--muted); text-align:left; gap:.25rem; }}
    .kpi .value {{ font-size:1.9rem; font-weight:700; color:#111827; margin-top:.45rem; letter-spacing:-.02em; }}
    .kpi .value.alert {{ color:var(--red); }}
    .kpi .sub {{ font-size:.72rem; color:var(--muted); margin-top:.2rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    .dots {{ color:#9ca3af; letter-spacing:1px; font-weight:700; }}
    .note {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:.9rem 1.15rem; margin-top:.75rem; }}
    .note-title {{ font-weight:700; font-size:.95rem; margin-bottom:.4rem; }}
    .note ul {{ margin:0; padding-left:1.2rem; color:#374151; font-size:.86rem; }}
    .note li {{ margin:.25rem 0; }}
    .two-col {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.85rem; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:.9rem 1rem; overflow-x:auto; }}
    .card-head {{ display:flex; justify-content:space-between; align-items:center; font-weight:700; font-size:.86rem; margin-bottom:.6rem; color:#1f2937; }}
    .card img {{ width:100%; height:auto; display:block; border-radius:4px; }}
    table {{ width:100%; border-collapse:collapse; font-size:.84rem; }}
    th, td {{ text-align:left; padding:.48rem .6rem; border-bottom:1px solid #f0f2f5; }}
    th {{ color:var(--muted); font-weight:600; font-size:.78rem; border-bottom:1px solid var(--border); }}
    tr:last-child td {{ border-bottom:none; }}
    .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
    .foot {{ margin-top:1.5rem; font-size:.78rem; color:var(--muted); text-align:right; }}
    .foot a {{ color:var(--blue); text-decoration:none; }}
    @media (max-width:1024px) {{ .kpi-grid {{ grid-template-columns:repeat(3,minmax(0,1fr)); }} }}
    @media (max-width:720px) {{ .kpi-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .two-col {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="topbar">
      <h1>PriceScribe Data Science Dashboard</h1>
      <a class="dataset-pill" href="{dataset_url}" target="_blank" rel="noopener noreferrer">
        <span>Dataset:</span><strong>McAuley-Lab / Amazon-Reviews-2023</strong>
      </a>
    </header>

    <div class="filters">
      <span class="chip">Config: <b>raw_meta_Electronics</b></span>
      <span class="chip">Split: <b>full</b></span>
      <span class="chip">Chart cap: <b>&le; ${cap:,}</b></span>
      <span class="chip">Source: <b>{html.escape(source_label)}</b></span>
    </div>

    <h2>1 &middot; Dataset at a glance</h2>
    <section class="kpi-grid">
      <div class="kpi"><div class="top"><span>Total raw rows</span><span class="dots">···</span></div><div class="value">{total/1e6:.2f}M</div><div class="sub">{total:,} records</div></div>
      <div class="kpi"><div class="top"><span>Valid priced items</span><span class="dots">···</span></div><div class="value">{valid/1e3:.0f}K</div><div class="sub">{100*valid/total:.1f}% of raw</div></div>
      <div class="kpi"><div class="top"><span>Median price</span><span class="dots">···</span></div><div class="value">${ps['median']:,.2f}</div><div class="sub">Mean: ${ps['mean']:,.2f}</div></div>
      <div class="kpi"><div class="top"><span>Highest price</span><span class="dots">···</span></div><div class="value">${hi['price']/1e3:.1f}K</div><div class="sub" title="{html.escape(hi['title'])}">{html.escape(hi['title'][:28])}</div></div>
      <div class="kpi"><div class="top"><span>Median text length</span><span class="dots">···</span></div><div class="value">{ts['median']:,.0f}</div><div class="sub">chars (mean {ts['mean']:,.0f})</div></div>
      <div class="kpi"><div class="top"><span>Missing prices</span><span class="dots">···</span></div><div class="value alert">{null_pct:.1f}%</div><div class="sub">{summary['null_prices']:,} rows</div></div>
    </section>

    <div class="note">
      <div class="note-title">What needs attention</div>
      <ul>
        <li>{html.escape(note)}</li>
        <li><b>{ps['outlier_count']:,} items ({ps['outlier_pct']}%)</b> exceed the IQR upper fence (${ps['outlier_high']:,.2f}); charts cap at <b>${cap:,}</b> ({summary.get('above_cap_count', 0):,} rows above cap) so the core market stays readable.</li>
        <li><b>{summary['duplicate_titles']:,} duplicate titles</b>, <b>{summary['zero_prices']:,} zero-dollar listings</b> (lowest: {html.escape(lo['title'][:45])} at ${lo['price']:,.2f}), and <b>{summary['empty_text']:,} empty titles</b> need handling in preprocessing.</li>
      </ul>
    </div>

    <h2>2 &middot; Price distributions &amp; data quality</h2>
    <section class="two-col">
      {fig_cards}
    </section>

    <h2>3 &middot; Data quality &amp; length quartiles</h2>
    <section class="two-col">
      <div class="card">
        <div class="card-head"><span>Data Quality Summary</span><span class="dots">···</span></div>
        <table>
          <thead><tr><th>Check</th><th class="num">Count</th><th class="num">% of Raw</th></tr></thead>
          <tbody>
            <tr><td><strong>Valid priced items</strong></td><td class="num"><strong>{valid:,}</strong></td><td class="num"><strong>{100*valid/total:.1f}%</strong></td></tr>
            <tr><td>Null / N/A prices</td><td class="num">{summary['null_prices']:,}</td><td class="num">{null_pct:.1f}%</td></tr>
            <tr><td>Duplicate titles</td><td class="num">{summary['duplicate_titles']:,}</td><td class="num">{100*summary['duplicate_titles']/total:.1f}%</td></tr>
            <tr><td>Above ${cap:,} (excluded from charts)</td><td class="num">{summary.get('above_cap_count', 0):,}</td><td class="num">{100*summary.get('above_cap_count', 0)/total:.3f}%</td></tr>
            <tr><td>Empty text records (0 chars)</td><td class="num">{summary['empty_text']:,}</td><td class="num">{100*summary['empty_text']/total:.3f}%</td></tr>
            <tr><td>Zero prices ($0.00)</td><td class="num">{summary['zero_prices']:,}</td><td class="num">{100*summary['zero_prices']/total:.3f}%</td></tr>
            <tr><td>Negative prices</td><td class="num">{summary['negative_prices']:,}</td><td class="num">{100*summary['negative_prices']/total:.3f}%</td></tr>
            <tr><td>Null text records</td><td class="num">{summary['null_text']:,}</td><td class="num">{100*summary['null_text']/total:.3f}%</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card">
        <div class="card-head"><span>Price Range by Text Length Quartile (&le; ${cap:,})</span><span class="dots">···</span></div>
        <table>
          <thead><tr><th>Text Length Range</th><th>Count</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th></tr></thead>
          <tbody>{bin_rows}</tbody>
        </table>
      </div>
    </section>

    <p class="foot">Reference dataset: <a href="{dataset_url}" target="_blank" rel="noopener noreferrer">{dataset_url}</a></p>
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
