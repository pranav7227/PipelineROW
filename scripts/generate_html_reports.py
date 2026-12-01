"""
scripts/generate_html_reports.py
Generates clean, readable, self-contained HTML reports for Phase 2:
  - Multi-spectral views (Natural RGB, False-colour CIR, NDVI)
  - Metadata sidecar summaries
  - Gemini 3.1 Pro findings
  - Qwen3-VL-8B findings
  - Model comparison & ground-truth land-cover transition matrix
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs" / "phase2"
COMP_DIR = OUTPUTS_DIR / "comparisons"
VIS_DIR = OUTPUTS_DIR / "visualisations"
REPORTS_DIR = ROOT / "reports"


def generate_pair_html(pair_id: str, comp_data: dict) -> Path:
    """Generate an HTML report for a single image pair."""
    aoi_id = comp_data.get("aoi_id", "")
    before_date = comp_data.get("before_date", "")
    after_date = comp_data.get("after_date", "")
    eval_sum = comp_data.get("evaluation_summary", {})
    gt_trans = comp_data.get("ground_truth_label_transitions", {})
    gemini = comp_data.get("gemini_findings", {}) or {}
    qwen = comp_data.get("qwen_findings", {}) or {}

    # Image links (relative to HTML in outputs/phase2/)
    plate_rel = f"visualisations/{pair_id}/{pair_id}_comparison_plate.png"
    earlier_rgb_rel = f"visualisations/{pair_id}/{pair_id}_earlier_rgb.png"
    later_rgb_rel = f"visualisations/{pair_id}/{pair_id}_later_rgb.png"
    earlier_cir_rel = f"visualisations/{pair_id}/{pair_id}_earlier_cir.png"
    later_cir_rel = f"visualisations/{pair_id}/{pair_id}_later_cir.png"
    earlier_ndvi_rel = f"visualisations/{pair_id}/{pair_id}_earlier_ndvi.png"
    later_ndvi_rel = f"visualisations/{pair_id}/{pair_id}_later_ndvi.png"

    # Transitions HTML table
    transitions_rows = ""
    if gt_trans.get("status") == "success":
        for k, v in gt_trans.get("transitions", {}).items():
            transitions_rows += f"<tr><td>{k}</td><td>{v['pixel_count']}</td><td>{v['percentage']}%</td></tr>"
    else:
        transitions_rows = "<tr><td colspan='3'>Semantic label masks not available for this pair</td></tr>"

    # Gemini changes list
    gemini_changes_html = ""
    for c in gemini.get("observed_changes", []):
        gemini_changes_html += f"""
        <div class="change-card">
            <h4>[{c.get('change_id')}] {c.get('category')}</h4>
            <p><strong>Region:</strong> {c.get('approximate_region')}</p>
            <p><strong>Evidence:</strong> {c.get('supporting_visual_evidence')}</p>
            <p><strong>Inferred Cause:</strong> {c.get('possible_explanation')}</p>
            <p><strong>Physical Disturbance:</strong> {'Yes' if c.get('is_physical_disturbance') else 'No (Seasonal/Agricultural)'} | <strong>Uncertainty:</strong> {c.get('uncertainty')}</p>
        </div>
        """

    # Qwen changes list
    qwen_changes_html = ""
    if qwen.get("observed_changes"):
        for c in qwen.get("observed_changes", []):
            qwen_changes_html += f"""
            <div class="change-card">
                <h4>[{c.get('change_id')}] {c.get('category')}</h4>
                <p><strong>Region:</strong> {c.get('approximate_region')}</p>
                <p><strong>Evidence:</strong> {c.get('supporting_visual_evidence')}</p>
                <p><strong>Inferred Cause:</strong> {c.get('possible_explanation')}</p>
                <p><strong>Physical Disturbance:</strong> {'Yes' if c.get('is_physical_disturbance') else 'No (Seasonal/Agricultural)'} | <strong>Uncertainty:</strong> {c.get('uncertainty')}</p>
            </div>
            """
    else:
        qwen_changes_html = f"<p><em>{qwen.get('message', 'Qwen analysis not executed.')}</em></p>"

    # Gemini ROW
    g_row = gemini.get("pipeline_row_assessment", {})
    q_row = qwen.get("pipeline_row_assessment", {})

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Phase 2 Report: {pair_id}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 20px; background: #f8f9fa; color: #212529; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: #ffffff; padding: 30px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
        h1, h2, h3 {{ color: #1a365d; }}
        .header {{ border-bottom: 2px solid #e2e8f0; padding-bottom: 15px; margin-bottom: 20px; }}
        .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; background: #edf2f7; padding: 15px; border-radius: 6px; }}
        .meta-item {{ font-size: 0.9em; }}
        .meta-label {{ font-weight: bold; color: #4a5568; }}
        .plate-box {{ text-align: center; margin: 25px 0; }}
        .plate-box img {{ max-width: 100%; height: auto; border: 1px solid #cbd5e0; border-radius: 6px; }}
        .models-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }}
        .model-col {{ background: #f7fafc; padding: 20px; border-radius: 6px; border: 1px solid #e2e8f0; }}
        .change-card {{ background: #ffffff; padding: 12px; margin-bottom: 12px; border-radius: 4px; border-left: 4px solid #3182ce; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .change-card h4 {{ margin: 0 0 8px 0; color: #2b6cb0; font-size: 1em; }}
        .change-card p {{ margin: 4px 0; font-size: 0.88em; line-height: 1.4; }}
        .comparison-box {{ background: #ebf8ff; border: 1px solid #bee3f8; padding: 20px; border-radius: 6px; margin: 25px 0; }}
        .risk-badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 0.85em; text-transform: uppercase; }}
        .risk-low {{ background: #c6f6d5; color: #22543d; }}
        .risk-medium {{ background: #feebc8; color: #7b341e; }}
        .risk-high {{ background: #fed7d7; color: #742a2a; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.9em; }}
        th, td {{ border: 1px solid #e2e8f0; padding: 8px 12px; text-align: left; }}
        th {{ background: #edf2f7; }}
        .nav-back {{ margin-bottom: 15px; font-size: 0.9em; }}
        .nav-back a {{ color: #3182ce; text-decoration: none; }}
    </style>
</head>
<body>
<div class="container">
    <div class="nav-back"><a href="index.html">&larr; Back to Phase 2 Index</a></div>
    
    <div class="header">
        <h1>Pipeline ROW Monitoring – Multimodal Image Understanding</h1>
        <p><strong>Pair:</strong> <code>{pair_id}</code> | <strong>AOI:</strong> <code>{aoi_id}</code></p>
    </div>

    <div class="meta-grid">
        <div class="meta-item"><span class="meta-label">Observation 1:</span> {before_date}</div>
        <div class="meta-item"><span class="meta-label">Observation 2:</span> {after_date}</div>
        <div class="meta-item"><span class="meta-label">Native GSD:</span> 3.0 m / pixel</div>
        <div class="meta-item"><span class="meta-label">Spectral Bands:</span> Blue, Green, Red, Narrow NIR</div>
        <div class="meta-item"><span class="meta-label">Gemini ROW Assessment:</span> <span class="risk-badge risk-{g_row.get('risk_level', 'low')}">{g_row.get('risk_level', 'low')}</span></div>
        <div class="meta-item"><span class="meta-label">Qwen ROW Assessment:</span> <span class="risk-badge risk-{q_row.get('risk_level', 'low')}">{q_row.get('risk_level', 'low')}</span></div>
    </div>

    <h2>1. Multispectral Visual Representations</h2>
    <p>High-resolution comparison plate presented to the multimodal models. Row 1: Earlier date (RGB, CIR, NDVI). Row 2: Later date (RGB, CIR, NDVI).</p>
    <div class="plate-box">
        <img src="{plate_rel}" alt="Multispectral comparison plate">
    </div>

    <h2>2. Model Comparison & Synthesis</h2>
    <div class="comparison-box">
        <h3>Model Agreement Summary</h3>
        <p><strong>Landscape Agreement:</strong> {eval_sum.get('landscape_consistency')}</p>
        <p><strong>Changes Detected by Both:</strong> {', '.join(eval_sum.get('concordant_changes', [])) or 'None'}</p>
        <p><strong>Gemini Unique Detections:</strong> {', '.join(eval_sum.get('gemini_only_changes', [])) or 'None'}</p>
        <p><strong>Qwen Unique Detections:</strong> {', '.join(eval_sum.get('qwen_only_changes', [])) or 'None'}</p>
        <p><strong>ROW Encroachment Agreement:</strong> {'Full Concordance (No encroachment)' if eval_sum.get('encroachment_agreement') else 'Divergent or Pending'}</p>
    </div>

    <h2>3. Ground-Truth Semantic Transitions (DynamicEarthNet Labels)</h2>
    <p>Monthly 7-class transition metrics across the 512 &times; 512 scene:</p>
    <table>
        <thead>
            <tr><th>Transition (Earlier &rarr; Later)</th><th>Pixel Count</th><th>Scene Percentage</th></tr>
        </thead>
        <tbody>
            {transitions_rows}
        </tbody>
    </table>

    <h2>4. Independent Model Findings</h2>
    <div class="models-grid">
        <!-- Gemini Column -->
        <div class="model-col">
            <h3>Gemini 3.1 Pro</h3>
            <p><strong>Status:</strong> {gemini.get('model_metadata', {}).get('mode', 'Processed')}</p>
            <h4>Landscape Understanding:</h4>
            <p>{gemini.get('landscape_overview', 'N/A')}</p>
            
            <h4>Observed Changes:</h4>
            {gemini_changes_html}

            <h4>Pipeline ROW Assessment:</h4>
            <p><strong>Encroachment Detected:</strong> {'Yes' if g_row.get('encroachment_detected') else 'No'}</p>
            <p>{g_row.get('summary', 'N/A')}</p>
        </div>

        <!-- Qwen Column -->
        <div class="model-col">
            <h3>Qwen3-VL-8B-Instruct</h3>
            <p><strong>Status:</strong> {qwen.get('model_metadata', {}).get('mode', qwen.get('status', 'Processed'))}</p>
            <h4>Landscape Understanding:</h4>
            <p>{qwen.get('landscape_overview', 'N/A')}</p>

            <h4>Observed Changes:</h4>
            {qwen_changes_html}

            <h4>Pipeline ROW Assessment:</h4>
            <p><strong>Encroachment Detected:</strong> {'Yes' if q_row.get('encroachment_detected') else 'No'}</p>
            <p>{q_row.get('summary', 'N/A')}</p>
        </div>
    </div>
</div>
</body>
</html>
"""
    out_html = OUTPUTS_DIR / f"{pair_id}_report.html"
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[HTML Report] Generated: {out_html}")
    return out_html


def generate_index_html():
    """Generate master index.html for Phase 2 outputs."""
    cat_file = REPORTS_DIR / "02_pair_catalogue.json"
    if not cat_file.exists():
        return

    with open(cat_file, "r") as f:
        cat = json.load(f)

    rows = ""
    for p in cat.get("pairs", []):
        pair_id = p["pair_id"]
        comp_file = COMP_DIR / f"{pair_id}_comparison.json"
        comp_data = {}
        if comp_file.exists():
            with open(comp_file, "r", encoding="utf-8") as f:
                comp_data = json.load(f)

        eval_sum = comp_data.get("evaluation_summary", {})
        concordant = ", ".join(eval_sum.get("concordant_changes", [])) or "Reviewed"

        rows += f"""
        <tr>
            <td><strong><code>{pair_id}</code></strong></td>
            <td>{p.get('aoi_id')}</td>
            <td>{p.get('before_date')} ({p.get('season_before')}) &rarr; {p.get('after_date')} ({p.get('season_after')})</td>
            <td>{p.get('gap_days')} days</td>
            <td>{concordant}</td>
            <td><a href="{pair_id}_report.html" target="_blank">View Report &rarr;</a></td>
        </tr>
        """

    index_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Phase 2: Multimodal Satellite Image Understanding</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 25px; background: #f8f9fa; color: #212529; }}
        .container {{ max-width: 1100px; margin: 0 auto; background: #ffffff; padding: 30px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
        h1 {{ color: #1a365d; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 0.92em; }}
        th, td {{ border: 1px solid #e2e8f0; padding: 10px 14px; text-align: left; }}
        th {{ background: #edf2f7; color: #2d3748; }}
        tr:hover {{ background: #f7fafc; }}
        a {{ color: #3182ce; text-decoration: none; font-weight: bold; }}
        a:hover {{ text-decoration: underline; }}
        .badge {{ background: #e2e8f0; padding: 3px 8px; border-radius: 4px; font-size: 0.85em; }}
    </style>
</head>
<body>
<div class="container">
    <h1>Phase 2: Multimodal Satellite Image Understanding & Change Detection</h1>
    <p>Satellite-Based Pipeline Right-of-Way (ROW) Monitoring | Evaluated Models: <strong>Gemini 3.1 Pro</strong> &amp; <strong>Qwen3-VL-8B-Instruct</strong>.</p>
    
    <h2>Catalogued Pair Analysis Reports</h2>
    <table>
        <thead>
            <tr>
                <th>Pair ID</th>
                <th>AOI</th>
                <th>Dates (Seasons)</th>
                <th>Temporal Gap</th>
                <th>Detected Categories</th>
                <th>Report Link</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>
</div>
</body>
</html>
"""
    index_path = OUTPUTS_DIR / "index.html"
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_content)
    print(f"[Index] Generated: {index_path}")
    return index_path


def main():
    cat_file = REPORTS_DIR / "02_pair_catalogue.json"
    if not cat_file.exists():
        print(f"Catalogue not found at {cat_file}")
        return

    with open(cat_file, "r") as f:
        cat = json.load(f)

    for p in cat.get("pairs", []):
        pair_id = p["pair_id"]
        comp_file = COMP_DIR / f"{pair_id}_comparison.json"
        if comp_file.exists():
            with open(comp_file, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            generate_pair_html(pair_id, cdata)

    generate_index_html()


if __name__ == "__main__":
    main()

