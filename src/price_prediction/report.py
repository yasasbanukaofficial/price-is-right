"""Build a modern static HTML EDA report (``reports/index.html``) from real dataset outputs."""

import argparse
import html
import json
from pathlib import Path
from typing import Any


def render_html(summary: dict[str, Any], figures: list[str], source_label: str) -> str:
    """Render a self-contained modern HTML dashboard for the EDA summary and figures."""
    ps = summary["price_stats"]
    ts = summary["text_length_stats"]
    hi = summary["highest_item"] or {"title": "N/A", "price": 0}
    lo = summary["lowest_item"] or {"title": "N/A", "price": 0}

    bin_rows = "\n".join(
        f"<tr><td>{html.escape(str(r['length_bin']))}</td><td>{r['count']:,}</td>"
        f"<td>${r['mean']:,.2f}</td><td>${r['median']:,.2f}</td>"
        f"<td>${r['min']:,.2f}</td><td>${r['max']:,.2f}</td></tr>"
        for r in summary["price_by_length_bin"]
    ) or "<tr><td colspan='6'>Not enough distinct text-length bins.</td></tr>"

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
      <p class="muted">Amazon Reviews 2023 (<code>raw_meta_Electronics</code>) | Automated CI/CD Report</p>
    </header>

    <section class="grid">
      <div class="kpi"><div class="label">Total Records</div><div class="value">{summary['total_rows']:,}</div><div class="sub">{summary['valid_price_rows']:,} valid prices</div></div>
      <div class="kpi"><div class="label">Mean Price</div><div class="value">${ps['mean']:,.2f}</div><div class="sub">Median: ${ps['median']:,.2f}</div></div>
      <div class="kpi"><div class="label">Highest Price</div><div class="value">${hi['price']:,.2f}</div><div class="sub">{html.escape(hi['title'][:52])}</div></div>
      <div class="kpi"><div class="label">Lowest Price</div><div class="value">${lo['price']:,.2f}</div><div class="sub">{html.escape(lo['title'][:52])}</div></div>
      <div class="kpi"><div class="label">Outliers (IQR)</div><div class="value">{ps['outlier_count']:,}</div><div class="sub">{ps['outlier_pct']}% (&gt; ${ps['outlier_high']:,.2f})</div></div>
      <div class="kpi"><div class="label">Median Text Length</div><div class="value">{ts['median']:,.0f}</div><div class="sub">chars (mean {ts['mean']:,.1f})</div></div>
    </section>

    <h2>Data Quality Summary</h2>
    <div class="card">
      <table>
        <thead><tr><th>Check</th><th>Count</th></tr></thead>
        <tbody>
          <tr><td>Null / N/A prices</td><td>{summary['null_prices']:,}</td></tr>
          <tr><td>Zero prices ($0.00)</td><td>{summary['zero_prices']:,}</td></tr>
          <tr><td>Negative prices</td><td>{summary['negative_prices']:,}</td></tr>
          <tr><td>Duplicate titles</td><td>{summary['duplicate_titles']:,}</td></tr>
          <tr><td>Null text records</td><td>{summary['null_text']:,}</td></tr>
          <tr><td>Empty text records (0 chars)</td><td>{summary['empty_text']:,}</td></tr>
        </tbody>
      </table>
    </div>

    <h2>Price Range by Text Length Quartile</h2>
    <div class="card">
      <table>
        <thead><tr><th>Text Length Range (chars)</th><th>Count</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th></tr></thead>
        <tbody>{bin_rows}</tbody>
      </table>
    </div>

    <h2>Visualizations</h2>
    {fig_cards}
  </div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reports/index.html from real dataset or saved summary.json.")
    parser.add_argument("--input", type=Path, default=None, help="CSV/Parquet file with title, price, full.")
    parser.add_argument("--summary", type=Path, default=None, help="Precomputed real summary.json to re-render HTML.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"), help="Output directory for index.html and figures/.")
    args = parser.parse_args()

    if args.summary and args.summary.exists():
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        fig_dir = args.out_dir / "figures"
        figures = sorted(p.name for p in fig_dir.glob("*.png")) if fig_dir.exists() else []
        source_label = "Full Dataset: raw_meta_Electronics (full)"
    elif args.input and args.input.exists():
        import pandas as pd

        from price_prediction.eda import compute_eda_summary, generate_eda_plots

        df = pd.read_parquet(args.input) if args.input.suffix == ".parquet" else pd.read_csv(args.input)
        summary = compute_eda_summary(df)
        figures = generate_eda_plots(df, args.out_dir / "figures")
        source_label = f"Dataset: {args.input.name}"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        raise SystemExit("Provide --input <file> or --summary <summary.json>. Synthetic/fake data is disabled.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "index.html").write_text(render_html(summary, figures, source_label), encoding="utf-8")
    print(f"Generated {args.out_dir / 'index.html'} with {len(figures)} figures.")


if __name__ == "__main__":
    main()
