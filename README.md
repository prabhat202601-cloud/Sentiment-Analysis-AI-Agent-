# Restaurant Sentiment Analysis Agent
An AI agent that reads restaurant reviews, analyses sentiment using Claude API, and generates a full HTML dashboard and PDF report with charts and a corrective action plan.

## What it does

1. Loads reviews from a CSV file
2. Sends reviews to Claude API in batches for sentiment labelling (Positive / Neutral / Negative)
3. Extracts recurring themes — food quality, service, ambience, cleanliness, wait time
4. Generates 4 charts — sentiment donut, theme bar chart, rating distribution, trend over time
5. Asks Claude to write a professional corrective action plan for the restaurant owner
6. Outputs a self-contained HTML dashboard and a PDF report

## Output

- Sentiment breakdown (Positive / Neutral / Negative %)
- Theme analysis (what customers talk about most)
- Rating distribution (1 to 5 stars)
- Sentiment trend over time
- Review highlights (best and worst quotes)
- AI written action plan with priority fixes and long-term improvements

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core agent logic |
| Claude API (claude-sonnet-4-6) | Sentiment analysis + action plan |
| Pandas | Data loading and cleaning |
| Chart.js | Interactive charts in HTML |
| WeasyPrint | HTML to PDF conversion |

## CSV format required

Your CSV must have these columns:
- `review_text` — the review content
- `rating` — numerical rating (1 to 5)
- `restaurant_name` — name of the restaurant (optional, for filtering)
- `review_date` — date of the review (optional, for trend chart)

## Setup

```bash
pip install -r requirements.txt
```

Add your Claude API key in agent.py line 16 or set as environment variable:
```bash
export ANTHROPIC_API_KEY="your-key-here"
```

## Usage

```bash
# Analyse all restaurants in the CSV
python agent.py --csv restaurant_reviews.csv

# Analyse a specific restaurant
python agent.py --csv restaurant_reviews.csv --restaurant "The Spice Garden"
```

## Sample output

The agent generates:
- `reports/dashboard_[name]_[date].html` — open in any browser
- `reports/report_[name]_[date].pdf` — shareable PDF report

---
Built by Puru Tiwari · Claude API + Python + Chart.js
