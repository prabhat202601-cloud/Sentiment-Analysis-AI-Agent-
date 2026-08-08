"""
Restaurant Sentiment Analysis Agent
-------------------------------------
Reads restaurant reviews CSV, analyses sentiment with Claude API,
generates charts and produces both an HTML dashboard and a PDF report.

Usage:
    python agent.py --csv reviews.csv --restaurant "The Spice Garden"
    python agent.py --csv reviews.csv  (analyses all restaurants)
"""

import os
import json
import argparse
import pandas as pd
from datetime import datetime
from collections import Counter
import anthropic

# ── CONFIG ────────────────────────────────────────────────────────────────────
CLAUDE_API_KEY  = os.environ.get("ANTHROPIC_API_KEY", "your claude api key here")
BATCH_SIZE      = 10   # Reviews per Claude API call
OUTPUT_DIR      = "reports"
# ─────────────────────────────────────────────────────────────────────────────


# ── STEP 1: LOAD & FILTER DATA ────────────────────────────────────────────────
def load_reviews(csv_path: str, restaurant_name: str = None) -> pd.DataFrame:
    """Load reviews CSV and optionally filter by restaurant."""
    df = pd.read_csv(csv_path)
    required = ['review_text', 'rating']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"CSV must have a '{col}' column")

    if restaurant_name and 'restaurant_name' in df.columns:
        df = df[df['restaurant_name'].str.lower() == restaurant_name.lower()]
        if df.empty:
            raise ValueError(f"No reviews found for: {restaurant_name}")

    df = df.dropna(subset=['review_text', 'rating'])
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df = df.dropna(subset=['rating'])
    print(f"\n Loaded {len(df)} reviews")
    return df.reset_index(drop=True)


# ── STEP 2: CLAUDE SENTIMENT ANALYSIS ────────────────────────────────────────
def analyse_batch(client, reviews_batch: list) -> list:
    """Send a batch of reviews to Claude and get structured sentiment back."""
    reviews_text = ""
    for i, r in enumerate(reviews_batch, 1):
        reviews_text += f"\nREVIEW {i} (Rating: {r['rating']}/5):\n{r['review_text']}\n"

    prompt = f"""Analyse these restaurant reviews and return ONLY a JSON array.
For each review return exactly:
{{"review_num": 1, "sentiment": "Positive", "themes": ["food quality", "service"], "key_phrase": "short quote from the review"}}

Sentiment must be exactly one of: Positive, Neutral, Negative
Themes must be from: food quality, service, ambience, cleanliness, value for money, wait time, portion size
Return ONLY the JSON array with no other text.

Reviews to analyse:
{reviews_text}"""

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = message.content[0].text.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


def analyse_all_reviews(df: pd.DataFrame) -> list:
    """Analyse all reviews in batches."""
    client  = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
    reviews = df[['review_text', 'rating']].to_dict('records')
    results = []
    total   = len(reviews)

    print(f"\n Analysing {total} reviews with Claude...")
    for i in range(0, total, BATCH_SIZE):
        batch     = reviews[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_b   = (total + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"   Batch {batch_num}/{total_b} ({len(batch)} reviews)...")

        try:
            batch_results = analyse_batch(client, batch)
            results.extend(batch_results)
        except Exception as e:
            print(f"   Batch {batch_num} error: {e}. Skipping.")

    print(f"   Analysed {len(results)} reviews successfully")
    return results


# ── STEP 3: GENERATE ACTION PLAN ─────────────────────────────────────────────
def generate_action_plan(client, sentiment_data: dict, restaurant_name: str) -> str:
    """Ask Claude to write a corrective action plan based on the analysis."""
    print("\n Generating AI action plan...")

    summary = f"""
Restaurant: {restaurant_name}
Total reviews: {sentiment_data['total']}
Positive: {sentiment_data['positive']} ({sentiment_data['positive_pct']:.0f}%)
Neutral:  {sentiment_data['neutral']}  ({sentiment_data['neutral_pct']:.0f}%)
Negative: {sentiment_data['negative']} ({sentiment_data['negative_pct']:.0f}%)

Top complaint themes: {', '.join(sentiment_data['top_complaints'])}
Top strength themes:  {', '.join(sentiment_data['top_strengths'])}

Sample negative reviews:
{chr(10).join(['- ' + r for r in sentiment_data['negative_quotes'][:5]])}
"""

    prompt = f"""You are a restaurant business consultant. Based on this review analysis, write a professional corrective action plan.

{summary}

Write the action plan with these sections:
1. OVERALL ASSESSMENT (2-3 sentences on the restaurant's current reputation)
2. PRIORITY ACTIONS (3-5 specific, actionable steps the owner should take immediately)
3. LONG-TERM IMPROVEMENTS (2-3 strategic improvements for the next 3-6 months)
4. WHAT TO PROTECT (2-3 things already working well that must be maintained)

Be specific, practical, and direct. Write for a restaurant owner, not an academic."""

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# ── STEP 4: AGGREGATE RESULTS ─────────────────────────────────────────────────
def aggregate(df: pd.DataFrame, results: list, restaurant_name: str) -> dict:
    """Combine Claude results with dataframe for full analysis."""
    sentiments = [r.get('sentiment', 'Neutral') for r in results]
    all_themes = []
    neg_quotes = []
    pos_quotes = []

    for r in results:
        all_themes.extend(r.get('themes', []))
        if r.get('sentiment') == 'Negative' and r.get('key_phrase'):
            neg_quotes.append(r['key_phrase'])
        if r.get('sentiment') == 'Positive' and r.get('key_phrase'):
            pos_quotes.append(r['key_phrase'])

    pos   = sentiments.count('Positive')
    neu   = sentiments.count('Neutral')
    neg   = sentiments.count('Negative')
    total = len(sentiments) or 1

    theme_counts   = Counter(all_themes)
    sorted_themes  = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)
    complaint_themes = [t for t, _ in sorted_themes if t in
                        ['wait time', 'cleanliness', 'value for money', 'service', 'food quality']]
    strength_themes  = [t for t, _ in sorted_themes if t not in complaint_themes]

    rating_dist = df['rating'].value_counts().sort_index().to_dict()

    monthly_sentiment = {}
    if 'review_date' in df.columns:
        df2 = df.copy()
        df2['month'] = pd.to_datetime(df2['review_date'], errors='coerce').dt.to_period('M').astype(str)
        df2['sentiment'] = sentiments[:len(df2)]
        for month, grp in df2.groupby('month'):
            s = grp['sentiment'].value_counts().to_dict()
            monthly_sentiment[month] = s

    return {
        'restaurant': restaurant_name,
        'total': total,
        'positive': pos, 'neutral': neu, 'negative': neg,
        'positive_pct': pos/total*100, 'neutral_pct': neu/total*100, 'negative_pct': neg/total*100,
        'rating_dist': rating_dist,
        'theme_counts': dict(sorted_themes),
        'top_complaints': complaint_themes[:3],
        'top_strengths': strength_themes[:3],
        'negative_quotes': neg_quotes[:8],
        'positive_quotes': pos_quotes[:8],
        'monthly_sentiment': monthly_sentiment,
        'date': datetime.now().strftime("%d %B %Y"),
    }


# ── STEP 5: BUILD HTML DASHBOARD ──────────────────────────────────────────────
def build_html(data: dict, action_plan: str) -> str:
    """Generate a self-contained HTML dashboard."""

    sentiment_labels = ['Positive', 'Neutral', 'Negative']
    sentiment_values = [data['positive'], data['neutral'], data['negative']]
    sentiment_colors = ['#1D9E75', '#EF9F27', '#E24B4A']

    themes      = list(data['theme_counts'].keys())[:8]
    theme_vals  = list(data['theme_counts'].values())[:8]

    ratings      = list(data['rating_dist'].keys())
    rating_vals  = list(data['rating_dist'].values())

    months        = list(data['monthly_sentiment'].keys())[-12:]
    pos_trend     = [data['monthly_sentiment'].get(m, {}).get('Positive', 0) for m in months]
    neg_trend     = [data['monthly_sentiment'].get(m, {}).get('Negative', 0) for m in months]

    neg_quotes_html = ''.join([f'<li>"{q}"</li>' for q in data['negative_quotes']])
    pos_quotes_html = ''.join([f'<li>"{q}"</li>' for q in data['positive_quotes']])
    action_html     = action_plan.replace('\n', '<br>')

    overall_score = round(
        (data['positive'] * 5 + data['neutral'] * 3 + data['negative'] * 1) / data['total'], 1
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sentiment Report — {data['restaurant']}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0 }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f5f5f0; color: #2c2c2a }}
  .header {{ background: #1a1a18; color: #fff; padding: 32px 40px }}
  .header h1 {{ font-size: 26px; font-weight: 500; margin-bottom: 6px }}
  .header p {{ font-size: 14px; opacity: .6 }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; padding: 24px 40px }}
  .kpi {{ background: #fff; border-radius: 12px; padding: 20px; border: 0.5px solid #e0dfd8 }}
  .kpi-val {{ font-size: 32px; font-weight: 500; margin-bottom: 4px }}
  .kpi-lbl {{ font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: .04em }}
  .green {{ color: #1D9E75 }} .amber {{ color: #EF9F27 }} .red {{ color: #E24B4A }}
  .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 0 40px }}
  .chart-card {{ background: #fff; border-radius: 12px; padding: 20px; border: 0.5px solid #e0dfd8 }}
  .chart-card h3 {{ font-size: 14px; font-weight: 500; margin-bottom: 16px; color: #444 }}
  .section {{ margin: 16px 40px; background: #fff; border-radius: 12px; padding: 24px; border: 0.5px solid #e0dfd8 }}
  .section h2 {{ font-size: 16px; font-weight: 500; margin-bottom: 16px; color: #1a1a18 }}
  .quotes-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px }}
  .quotes-col h4 {{ font-size: 13px; font-weight: 500; margin-bottom: 10px }}
  .quotes-col ul {{ list-style: none; display: flex; flex-direction: column; gap: 8px }}
  .quotes-col li {{ font-size: 13px; color: #555; background: #f9f9f6; padding: 10px 14px; border-radius: 8px; border-left: 3px solid #e0dfd8 }}
  .pos-col li {{ border-left-color: #1D9E75 }}
  .neg-col li {{ border-left-color: #E24B4A }}
  .action-plan {{ font-size: 14px; line-height: 1.8; color: #444; white-space: pre-wrap }}
  .footer {{ text-align: center; padding: 24px; font-size: 12px; color: #aaa }}
</style>
</head>
<body>

<div class="header">
  <h1>Sentiment Analysis Report — {data['restaurant']}</h1>
  <p>Generated on {data['date']} &nbsp;·&nbsp; {data['total']} reviews analysed &nbsp;·&nbsp; AI powered by Claude</p>
</div>

<div class="kpi-row">
  <div class="kpi"><div class="kpi-val green">{data['positive_pct']:.0f}%</div><div class="kpi-lbl">Positive reviews</div></div>
  <div class="kpi"><div class="kpi-val red">{data['negative_pct']:.0f}%</div><div class="kpi-lbl">Negative reviews</div></div>
  <div class="kpi"><div class="kpi-val amber">{data['neutral_pct']:.0f}%</div><div class="kpi-lbl">Neutral reviews</div></div>
  <div class="kpi"><div class="kpi-val">{overall_score}</div><div class="kpi-lbl">Overall sentiment score</div></div>
</div>

<div class="charts">
  <div class="chart-card"><h3>Sentiment breakdown</h3><canvas id="donut" height="200"></canvas></div>
  <div class="chart-card"><h3>Theme analysis</h3><canvas id="themes" height="200"></canvas></div>
  <div class="chart-card"><h3>Rating distribution</h3><canvas id="ratings" height="200"></canvas></div>
  <div class="chart-card"><h3>Sentiment trend over time</h3><canvas id="trend" height="200"></canvas></div>
</div>

<div class="section">
  <h2>Review highlights</h2>
  <div class="quotes-grid">
    <div class="quotes-col pos-col"><h4>What customers love</h4><ul>{pos_quotes_html}</ul></div>
    <div class="quotes-col neg-col"><h4>What needs fixing</h4><ul>{neg_quotes_html}</ul></div>
  </div>
</div>

<div class="section">
  <h2>AI generated action plan</h2>
  <div class="action-plan">{action_html}</div>
</div>

<div class="footer">Generated by Restaurant Sentiment Agent &nbsp;·&nbsp; Claude API + Python + Plotly</div>

<script>
const donutCtx = document.getElementById('donut').getContext('2d');
new Chart(donutCtx, {{
  type: 'doughnut',
  data: {{
    labels: {json.dumps(sentiment_labels)},
    datasets: [{{ data: {json.dumps(sentiment_values)}, backgroundColor: {json.dumps(sentiment_colors)}, borderWidth: 0 }}]
  }},
  options: {{ cutout: '65%', plugins: {{ legend: {{ position: 'bottom' }} }} }}
}});

const themeCtx = document.getElementById('themes').getContext('2d');
new Chart(themeCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(themes)},
    datasets: [{{ data: {json.dumps(theme_vals)}, backgroundColor: '#7F77DD', borderRadius: 6, borderWidth: 0 }}]
  }},
  options: {{ indexAxis: 'y', plugins: {{ legend: {{ display: false }} }}, scales: {{ x: {{ grid: {{ color: '#f0efe8' }} }}, y: {{ grid: {{ display: false }} }} }} }}
}});

const ratingCtx = document.getElementById('ratings').getContext('2d');
new Chart(ratingCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps([str(r) + ' star' for r in ratings])},
    datasets: [{{ data: {json.dumps(rating_vals)}, backgroundColor: ['#E24B4A','#F09595','#EF9F27','#5DCAA5','#1D9E75'], borderRadius: 6, borderWidth: 0 }}]
  }},
  options: {{ plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#f0efe8' }} }}, x: {{ grid: {{ display: false }} }} }} }}
}});

const trendCtx = document.getElementById('trend').getContext('2d');
new Chart(trendCtx, {{
  type: 'line',
  data: {{
    labels: {json.dumps(months)},
    datasets: [
      {{ label: 'Positive', data: {json.dumps(pos_trend)}, borderColor: '#1D9E75', backgroundColor: 'rgba(29,158,117,0.1)', tension: 0.3, fill: true, borderWidth: 2 }},
      {{ label: 'Negative', data: {json.dumps(neg_trend)}, borderColor: '#E24B4A', backgroundColor: 'rgba(226,75,74,0.1)', tension: 0.3, fill: true, borderWidth: 2 }}
    ]
  }},
  options: {{ plugins: {{ legend: {{ position: 'bottom' }} }}, scales: {{ y: {{ grid: {{ color: '#f0efe8' }} }}, x: {{ grid: {{ display: false }} }} }} }}
}});
</script>
</body>
</html>"""
    return html


# ── STEP 6: SAVE OUTPUTS ──────────────────────────────────────────────────────
def save_outputs(html: str, restaurant_name: str) -> tuple:
    """Save HTML dashboard and attempt PDF generation."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = restaurant_name.replace(' ', '_').replace('/', '-')
    date_str  = datetime.now().strftime('%Y%m%d_%H%M')

    html_path = os.path.join(OUTPUT_DIR, f"dashboard_{safe_name}_{date_str}.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n HTML dashboard saved: {html_path}")

    pdf_path = None
    try:
        from weasyprint import HTML
        pdf_path = os.path.join(OUTPUT_DIR, f"report_{safe_name}_{date_str}.pdf")
        HTML(string=html).write_pdf(pdf_path)
        print(f" PDF report saved:      {pdf_path}")
    except Exception as e:
        print(f" PDF skipped (WeasyPrint not available): {e}")
        print(f" Open the HTML file in Chrome and use Print > Save as PDF instead.")

    return html_path, pdf_path


# ── MAIN ─────────────────────────────────────────────────────────────────────
def run(csv_path: str, restaurant_name: str = "All Restaurants"):
    print(f"\n{'='*55}")
    print(f"  Restaurant Sentiment Agent")
    print(f"  Restaurant: {restaurant_name}")
    print(f"{'='*55}")

    df            = load_reviews(csv_path, None if restaurant_name == "All Restaurants" else restaurant_name)
    results       = analyse_all_reviews(df)
    data          = aggregate(df, results, restaurant_name)
    client        = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
    action_plan   = generate_action_plan(client, data, restaurant_name)
    html          = build_html(data, action_plan)
    html_path, _  = save_outputs(html, restaurant_name)

    print(f"\n{'='*55}")
    print(f"  Done!")
    print(f"  Positive: {data['positive_pct']:.0f}%  Neutral: {data['neutral_pct']:.0f}%  Negative: {data['negative_pct']:.0f}%")
    print(f"{'='*55}\n")
    return html_path


def read_html_as_base64(html_path: str) -> str:
    """Read HTML file and return as string for email embedding."""
    with open(html_path, 'r', encoding='utf-8') as f:
        return f.read()


# ── n8n WEBHOOK SERVER ────────────────────────────────────────────────────────
def start_server():
    """Start Flask server so n8n can trigger the agent via HTTP POST."""
    try:
        from flask import Flask, request, jsonify
        app = Flask(__name__)

        @app.route("/analyse", methods=["POST"])
        def analyse():
            data            = request.get_json()
            csv_path        = data.get("csv_path", "restaurant_reviews.csv")
            restaurant_name = data.get("restaurant", "All Restaurants")

            if not os.path.exists(csv_path):
                return jsonify({"error": f"CSV not found: {csv_path}"}), 400

            html_path = run(csv_path, restaurant_name)
            html_content = read_html_as_base64(html_path)

            return jsonify({
                "status":          "success",
                "restaurant":      restaurant_name,
                "html_path":       html_path,
                "html_content":    html_content,
                "summary":         f"Analysis complete for {restaurant_name}. Open the attached HTML dashboard to view results."
            })

        @app.route("/health", methods=["GET"])
        def health():
            return jsonify({"status": "running"})

        print("\n Webhook server running on http://localhost:5001")
        print("   n8n should POST to: http://localhost:5001/analyse")
        print('   Body: {"csv_path": "restaurant_reviews.csv", "restaurant": "The Spice Garden"}\n')
        app.run(host="0.0.0.0", port=5001, debug=False)

    except ImportError:
        print("Flask not installed. Run: pip install flask")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restaurant Sentiment Analysis Agent")
    parser.add_argument("--csv",        type=str, help="Path to reviews CSV")
    parser.add_argument("--restaurant", type=str, default="All Restaurants", help="Filter by restaurant name")
    parser.add_argument("--server",     action="store_true", help="Start webhook server for n8n")
    args = parser.parse_args()

    if args.server:
        start_server()
    elif args.csv:
        run(args.csv, args.restaurant)
    else:
        run("restaurant_reviews.csv", "All Restaurants")
