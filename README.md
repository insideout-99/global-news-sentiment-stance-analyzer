# Global News Sentiment & Stance Analyzer

An interactive Streamlit dashboard for analyzing sentiment and stance patterns in international news coverage.  
The project combines dataset exploration, visual analytics, and transformer-based zero-shot stance classification.

## What Changed in This Version

- Added a dedicated stance module (`stance_model.py`) using `facebook/bart-large-mnli`
- Added zero-shot stance labels: `supportive`, `neutral`, `oppositional`
- Added **Stance Distribution by Source** chart in the dashboard
- Added model performance improvements:
  - On-demand execution button (no auto rerun of expensive inference)
  - Cached model loading
  - Configurable sample size and batch size
- Added persistence:
  - Save stance predictions to `stance_predictions.csv`
  - Reuse saved predictions to avoid recomputing
  - Force recompute option when you want fresh outputs

## Project Overview

The dashboard analyzes news data from major outlets (BBC, CNN, Al Jazeera, Fox, TRT) across topics such as:

- Israel War
- Ukraine War
- Islamophobia
- US Elections
- China News

It supports both existing sentiment columns and newly computed stance predictions for source-level comparison.

## Dashboard Features

- Dataset preview with pagination
- Overall sentiment pie chart
- Sentiment distribution by source
- Topics vs sources heatmap
- Topics vs sources scatter plot
- Region-based choropleth map
- Word cloud from extracted keywords
- Topic-specific sentiment chart
- Zero-shot stance chart by source (stacked percentages)

## Stance Workflow

1. Enable **Zero-shot Stance** in the sidebar
2. Set rows and batch size
3. Click **Run stance analysis now**
4. Optionally save predictions to `stance_predictions.csv`
5. Reuse saved CSV on next runs, or click **Force recompute stance**

## Dataset

Main dataset columns include:

- `Source`
- `Link`
- `Headline`
- `Description`
- `Timestamp`
- `Region`
- `Author`
- `Article_Content`
- `Sentiment_Bias`
- `Keywords`

Generated stance output columns:

- `Predicted_Stance`
- `Stance_Confidence`

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack

- **App/UI:** `streamlit`
- **Data:** `pandas`, `numpy`
- **Visualization:** `plotly`, `matplotlib`, `seaborn`, `wordcloud`
- **NLP/ML:** `transformers`, `torch`, `torchvision`, `scikit-learn`, `shap`, `nltk`
- **Scraping:** `selenium`, `beautifulsoup4`

## Suggested GitHub Repository Name

`global-news-sentiment-stance-analyzer`
