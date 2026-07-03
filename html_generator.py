#!/usr/bin/env python3
"""
Shared HTML generation module for VLM benchmark results.
Used by both local_benchmark_synthetic.py and generate_updated_html.py
"""

import time
import base64
import os
import html


def encode_image_to_base64(image_path):
    """Read an image file and return a base64 data URI."""
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/png")
    return f"data:{mime_type};base64,{encoded}"


def generate_benchmark_html(summaries, output_path, title_prefix="VLM Benchmark Results", judge_model="unknown", updated_cases=None):
    """Generate an HTML report from benchmark results with hover effects for before/after images."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    # Group summaries by provider
    grouped = {}
    for s in summaries:
        grouped.setdefault(s.get("provider") or "Other", []).append(s)
    show_provider_headers = len(grouped) > 1

    # Build model comparison rows
    comparison_rows = ""
    for provider, group in grouped.items():
        if show_provider_headers:
            comparison_rows += f"""
        <tr class="provider-row">
          <td colspan="7">{html.escape(provider)}</td>
        </tr>"""
        for s in group:
            avg_judge = s.get("avg_judge_score")
            if avg_judge is not None:
                if avg_judge >= 8:
                    score_badge = f'<span style="color:#16a34a;font-weight:bold;font-size:1.1em;">★ {avg_judge:.1f}/10</span>'
                elif avg_judge >= 7:
                    score_badge = f'<span style="color:#16a34a;font-weight:bold;">{avg_judge:.1f}/10</span>'
                elif avg_judge >= 5:
                    score_badge = f'<span style="color:#d97706;font-weight:bold;">{avg_judge:.1f}/10</span>'
                elif avg_judge >= 4:
                    score_badge = f'<span style="color:#f59e0b;font-weight:bold;">{avg_judge:.1f}/10</span>'
                else:
                    score_badge = f'<span style="color:#dc2626;font-weight:bold;">{avg_judge:.1f}/10</span>'
            else:
                score_badge = '<span style="color:#999;">N/A</span>'

            comparison_rows += f"""
        <tr>
          <td>{html.escape(s["model"])}</td>
          <td>{s["avg_tokens_per_second"]:.1f}</td>
          <td>{s["avg_per_case_s"]:.2f}s</td>
          <td>{score_badge}</td>
          <td>{s.get("avg_peak_memory_gb", 0):.2f} GB</td>
          <td>{s["total_input_tokens"]}</td>
          <td>{s["total_output_tokens"]}</td>
        </tr>"""

    # Build per-test-case sections
    max_cases = max((len(s.get("results", [])) for s in summaries), default=0)
    test_case_sections = ""

    for case_idx in range(max_cases):
        # Get shared test case info from the first model that has this case
        case_info = None
        for s in summaries:
            results = s.get("results", [])
            if case_idx < len(results):
                case_info = results[case_idx]
                break

        if not case_info:
            continue

        question = case_info.get("question", "")
        grounded = case_info.get("grounded_answer", "")
        images = case_info.get("images", [case_info.get("image", "")])
        category = case_info.get("category", "")
        is_trivial = case_info.get("trivial", False)
        case_id = case_info.get("id", f"case-{case_idx+1}")

        # Embed image(s) - hover effect for before/after
        image_html = ""
        if len(images) > 1:
            # Two-image case: hover effect (show after on hover)
            before_img = after_img = None
            if images[0] and os.path.exists(images[0]):
                before_img = encode_image_to_base64(images[0])
            if len(images) > 1 and images[1] and os.path.exists(images[1]):
                after_img = encode_image_to_base64(images[1])

            if before_img and after_img:
                image_html = f'''
                <div class="hover-image-container">
                  <div class="hover-image-wrapper">
                    <img class="hover-before" src="{before_img}" alt="Before" />
                    <img class="hover-after" src="{after_img}" alt="After" />
                  </div>
                </div>'''
        else:
            # Single image case
            for img_path in images:
                if img_path and os.path.exists(img_path):
                    img_b64 = encode_image_to_base64(img_path)
                    image_html = f'<div class="single-image"><img src="{img_b64}" alt="{html.escape(img_path)}" /></div>'
                    break

        # Build comparison rows: one row per model
        comparison_rows_html = ""
        for s in summaries:
            results = s.get("results", [])
            if case_idx >= len(results):
                continue
            r = results[case_idx]

            score = r.get("accuracy_score")
            if score is not None:
                if score >= 8:
                    score_cell = f'<td style="color:#16a34a;font-weight:bold;">★ {score}/10</td>'
                elif score >= 7:
                    score_cell = f'<td style="color:#16a34a;font-weight:bold;">{score}/10</td>'
                elif score >= 5:
                    score_cell = f'<td style="color:#d97706;font-weight:bold;">{score}/10</td>'
                elif score >= 4:
                    score_cell = f'<td style="color:#f59e0b;font-weight:bold;">{score}/10</td>'
                else:
                    score_cell = f'<td style="color:#dc2626;font-weight:bold;">{score}/10</td>'
            else:
                score_cell = '<td style="color:#999;">N/A</td>'

            response_escaped = html.escape(r.get("model_response", ""))
            time_sec = r.get("time_seconds") or 0
            tps = r.get("tokens_per_second") or 0
            mem_gb = r.get("peak_memory_gb") or 0
            comparison_rows_html += f"""
            <tr>
              <td>{html.escape(s["model"])}</td>
              <td style="max-width:500px;">{response_escaped}</td>
              {score_cell}
              <td>{time_sec:.2f}s</td>
              <td>{tps:.1f}</td>
              <td>{mem_gb:.2f} GB</td>
            </tr>"""

        category_badge = f'<span style="background:#e0e7ff;color:#3730a3;padding:0.2rem 0.6rem;border-radius:9999px;font-size:0.8rem;font-weight:600;">{html.escape(category)}</span>' if category else ""
        trivial_badge = ' <span style="background:#fef3c7;color:#92400e;padding:0.1rem 0.3rem;border-radius:9999px;font-size:0.75rem;margin-left:0.5rem;">trivial</span>' if is_trivial else ""
        part_badge = f' <span style="background:#dbeafe;color:#1e40af;padding:0.2rem 0.6rem;border-radius:9999px;font-size:0.8rem;font-weight:600;margin-left:0.5rem;">Part {case_info.get("part", 1)}</span>' if case_info.get("part") else ""

        test_case_sections += f"""
    <div class="test-case-section">
      <h2>Test Case {html.escape(case_id)} {category_badge}{trivial_badge}{part_badge}</h2>
      <div class="case-content">
        <div class="case-images">
          {image_html}
        </div>
        <div class="case-details">
          <p><strong>Question:</strong> {html.escape(question)}</p>
          <p><strong>Expected Answer:</strong> {html.escape(grounded)}</p>
        </div>
      </div>
      <table>
        <thead>
          <tr><th>Model</th><th>Response</th><th>Score</th><th>Time</th><th>TPS</th><th>Peak Mem</th></tr>
        </thead>
        <tbody>{comparison_rows_html}
        </tbody>
      </table>
    </div>"""

    updated_text = f" | Updated Cases: {updated_cases}" if updated_cases else ""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title_prefix} - {timestamp}</title>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f8fafc; color: #1e293b; padding: 2rem; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    h1 {{ font-size: 2rem; margin-bottom: 0.5rem; color: #0f172a; }}
    .timestamp {{ color: #64748b; margin-bottom: 2rem; font-size: 0.95rem; }}
    .comparison {{ background: white; border-radius: 12px; padding: 1.5rem; margin-bottom: 2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .comparison h2 {{ font-size: 1.2rem; margin-bottom: 1rem; color: #334155; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th {{ background: #f1f5f9; padding: 0.75rem 1rem; text-align: left; font-weight: 600; color: #475569; border-bottom: 2px solid #e2e8f0; }}
    td {{ padding: 0.65rem 1rem; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
    tr:hover {{ background: #f8fafc; }}
    .provider-row td {{ background: #eef2ff; color: #3730a3; font-weight: 700; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 2px solid #c7d2fe; }}
    .provider-row:hover td {{ background: #eef2ff; }}
    .test-case-section {{ background: white; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .test-case-section h2 {{ font-size: 1.2rem; margin-bottom: 1rem; color: #334155; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.5rem; }}

    /* Image styles - hover effect */
    .case-content {{ margin-bottom: 1.5rem; }}
    .case-images {{ width: 100%; text-align: center; margin-bottom: 1.5rem; }}
    .hover-image-container {{ position: relative; display: inline-block; }}
    .hover-image-wrapper {{ position: relative; display: inline-block; }}
    .hover-before,
    .hover-after {{
      display: block;
      max-width: 100%;
      border-radius: 8px;
      border: 2px solid #e2e8f0;
    }}
    .hover-after {{
      position: absolute;
      top: 0;
      left: 0;
      opacity: 0;
      transition: opacity 0.3s ease;
    }}
    .hover-image-wrapper:hover .hover-after {{ opacity: 1; }}

    .single-image {{ text-align: center; }}
    .single-image img {{
      max-width: 100%;
      border-radius: 8px;
      border: 1px solid #e2e8f0;
    }}

    .case-details {{ background: #f8fafc; padding: 1rem 1.5rem; border-radius: 8px; border-left: 4px solid #3b82f6; }}
    .case-details p {{ margin-bottom: 0.5rem; line-height: 1.6; }}
    .case-details p:last-child {{ margin-bottom: 0; }}
    .case-details strong {{ color: #334155; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>🖥️ {title_prefix}</h1>
    <p class="timestamp">Generated: {timestamp} | Models: {len(summaries)} | Judge: {html.escape(judge_model)}{updated_text}</p>

    <div class="comparison">
      <h2>🏆 Model Performance Comparison</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Avg TPS</th><th>Avg/Case</th><th>Avg Score</th><th>Avg Peak Mem</th><th>Tokens In</th><th>Tokens Out</th></tr>
        </thead>
        <tbody>{comparison_rows}
        </tbody>
      </table>
    </div>
    {test_case_sections}
  </div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"HTML report generated: {output_path}")
    return output_path
