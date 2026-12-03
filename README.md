# Customer Feedback Intelligence Platform

An end-to-end NLP pipeline that turns 18,188 real Amazon product reviews into structured insight. It fine-tunes DistilBERT with LoRA for sentiment and aspect detection, groups reviews into topics with BERTopic, provides semantic search over the reviews (FAISS and ChromaDB with cross-encoder reranking), writes cluster summaries and a weekly report with an LLM (Groq, Llama 3.1 8B) and presents it all in a 5-page Streamlit dashboard. It addresses a common problem: product and customer teams have thousands of free-text reviews and no quick way to see what customers feel, which product areas they mention and what is trending.

**Live demo:** https://customer-feedback-intelligence-amazon.streamlit.app

---

## Key features

- **Sentiment analysis:** binary (positive/negative) classifier built on `distilbert-base-uncased` with LoRA adapters (PEFT, r=8, alpha=16). See `src/models/sentiment.py`.
- **Aspect detection:** multi-label classifier (DistilBERT + LoRA) for six aspects: price, quality, delivery, packaging, usability and customer service. Training labels come from keyword-based weak supervision, with an optional Groq LLM relabelling route (`src/data/llm_labeler.py`, `src/data/llm_labeler_batch.py`, `run_relabel_aspects.py`, `run_relabel_full.py`). See `src/models/aspect.py`.
- **Topic modelling:** BERTopic with UMAP and HDBSCAN over all 18,188 reviews (`src/models/topics.py`).
- **Semantic search:** `all-MiniLM-L6-v2` embeddings indexed in FAISS (speed) and ChromaDB (metadata-filtered search), reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`src/retrieval/`).
- **LLM insights:** Groq API (`llama-3.1-8b-instant`) writes a summary for each topic cluster, a trend analysis and a weekly report, with retry logic on API errors (`src/insights/`).
- **Interactive dashboard:** Streamlit app with 5 pages (Overview, Search, Analyze Review, Topics, Insights). It downloads the fine-tuned models from Hugging Face Hub at start-up (`dashboard/app.py`).
- **Config-driven:** hyperparameters, paths and model names live in `config.yaml`.

---

## Pipeline

```
Amazon Reviews 2023 (Hugging Face Datasets, 5 categories)
        |
Stage 1  run_stage1.py            load, clean, validate, split into train/val/test
        |
Stage 2  run_stage2_sentiment.py  DistilBERT + LoRA sentiment classifier
         run_stage2_aspect.py     DistilBERT + LoRA multi-label aspect classifier
         run_stage2_topics.py     BERTopic (UMAP + HDBSCAN)
        |
Stage 3  run_stage3_retrieval.py  sentence-transformer embeddings -> FAISS + ChromaDB, cross-encoder reranker
        |
Stage 4  run_stage4_insights.py   Groq Llama 3.1 8B: cluster summaries, trends, weekly report
        |
Stage 5  run_stage5_evaluation.py consolidated metrics, retrieval MRR / hit rate / latency
        |
Stage 6  dashboard/app.py         5-page Streamlit app (Streamlit Community Cloud)
```

---

## Tech stack

| Layer | Technology (as pinned in `requirements.txt`) |
|-------|-----------|
| Core ML | PyTorch 2.3.1, Transformers 4.44.0, Datasets 2.21.0 |
| Fine-tuning | PEFT 0.12.0 (LoRA) |
| Embeddings and reranking | sentence-transformers 3.0.1 (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Topic modelling | BERTopic 0.16.4, umap-learn 0.5.6, hdbscan 0.8.40 |
| Vector search | faiss-cpu 1.8.0, ChromaDB 0.5.5 |
| LLM | Groq API, `llama-3.1-8b-instant` |
| Data and metrics | pandas, NumPy, scikit-learn |
| Dashboard | Streamlit 1.37.0, Plotly |
| Model hosting | Hugging Face Hub |
| Testing and CI | pytest, pytest-cov, GitHub Actions, Codecov |

---

## Results and metrics

All figures come from the files in `data/evaluation/` and from `logs/pipeline.log`.

**Data** (`stage1_validation.json`)
- 18,188 reviews across 5 categories: Home and Kitchen 3,714, Clothing, Shoes and Jewellery 3,640, Sports and Outdoors 3,637, Electronics 3,610, Books 3,587.
- Sentiment balance: 49.0% positive, 51.0% negative. Median review length 363 characters.
- Model splits used for training (from the log): train 9,998, validation 4,098, test 4,092.

**Sentiment, DistilBERT + LoRA** (`sentiment_eval.json`, measured on the 4,092-review held-out test set)

| Metric | Score |
|--------|-------|
| Accuracy | 0.8991 (89.91%) |
| F1 weighted | 0.8991 |
| F1 macro | 0.8990 |
| Confusion matrix | [[1888, 198], [215, 1791]] |

LoRA trains about 740K of DistilBERT's roughly 67M parameters (about 1.09%). This comes from the model's `print_trainable_parameters()` call. The value is not stored in the saved logs.

**Aspect detection, DistilBERT + LoRA** (`aspect_eval.json`, same test set)

| Metric | Score |
|--------|-------|
| F1 micro | 0.3503 |
| F1 macro | 0.3201 |
| Hamming loss | 0.2671 |
| Per-aspect F1 | price 0.49, quality 0.34, customer service 0.33, delivery 0.31, usability 0.26, packaging 0.19 |

These scores are weak. The labels are keyword-based pseudo-labels, not human annotations. An LLM-relabelled variant scored lower (F1 micro 0.1906, `aspect_eval_llm.json`).

**Topics, BERTopic** (`topic_metrics.json`)
- 19 topics, topic diversity 0.9579.
- 4,037 reviews (22.2%) were assigned as outliers.

**Retrieval, FAISS + cross-encoder reranker** (`full_evaluation_report.json`)

| Metric | Value |
|--------|-------|
| Latency P50 | 215.66 ms |
| Latency P95 | 536.05 ms |
| Latency P99 | 575.32 ms |
| MRR | 1.0 (10-query test set) |
| Hit rate at 5 and at 10 | 1.0 (10-query test set) |

MRR and hit rate come from only 10 hand-written queries. They show the search works but are not a robust benchmark. Latencies were measured locally, not on the deployed app.

**LLM insights**
- 19 cluster summaries (`cluster_summaries.json`), trends (`trends.json`) and a weekly report (`weekly_report.md`).

---

## Project structure

```
customer-feedback-intelligence/
├── config.yaml                  hyperparameters, paths, model names
├── requirements.txt             Python 3.11 pipeline dependencies
├── requirements_streamlit.txt   dashboard dependencies
├── run_stage1.py                data pipeline
├── run_stage2_sentiment.py      sentiment training
├── run_stage2_aspect.py         aspect training
├── run_stage2_topics.py         topic modelling
├── run_stage3_retrieval.py      embeddings, indexes, reranker
├── run_stage4_insights.py       LLM insights
├── run_stage5_evaluation.py     evaluation report
├── run_relabel_aspects.py       optional LLM aspect relabelling (sample)
├── run_relabel_full.py          optional LLM aspect relabelling (batched)
├── data/
│   ├── processed/               train/val/test parquet files
│   └── evaluation/              metrics JSON, cluster summaries, weekly report
├── src/
│   ├── data/                    loader, preprocessor, dataloader, visualise, LLM labellers
│   ├── models/                  sentiment, aspect, topics
│   ├── retrieval/               embeddings, search (FAISS + ChromaDB), reranker
│   ├── insights/                summariser, trends, reports
│   ├── evaluation/              metrics
│   └── utils.py                 config, logging, seeding
├── dashboard/
│   ├── app.py                   Streamlit entry point
│   └── components/              overview, search, analyze, topics, insights
├── tests/                       pytest suite (46 tests)
├── logs/pipeline.log            training and evaluation log
└── .github/workflows/ci.yml     GitHub Actions CI
```

---

## Setup

Requirements: Python 3.11 (Python 3.12+ is not supported because of ML package compatibility), 8GB+ RAM recommended, Apple Silicon (MPS), CUDA or CPU.

```bash
git clone https://github.com/ravindrareddy-mallireddy/customer-feedback-intelligence.git
cd customer-feedback-intelligence
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root containing `GROQ_API_KEY=<your key>` (free at console.groq.com). Never commit this file.

## Run the pipeline

```bash
python run_stage1.py
python run_stage2_sentiment.py
python run_stage2_aspect.py
python run_stage2_topics.py
python run_stage3_retrieval.py
python run_stage4_insights.py
python run_stage5_evaluation.py
streamlit run dashboard/app.py
```

## Restoring models from Hugging Face Hub

The fine-tuned models are on Hugging Face Hub, so you do not need to retrain:

| Model | Link |
|-------|------|
| Sentiment | https://huggingface.co/rr1371859/customer-feedback-sentiment |
| Aspect | https://huggingface.co/rr1371859/customer-feedback-aspect |
| Topics | https://huggingface.co/rr1371859/customer-feedback-topics |

```python
from huggingface_hub import snapshot_download, login
login(token='your_hf_token')
snapshot_download('rr1371859/customer-feedback-sentiment', repo_type='model', local_dir='models/sentiment/best')
snapshot_download('rr1371859/customer-feedback-aspect', repo_type='model', local_dir='models/aspect/best')
snapshot_download('rr1371859/customer-feedback-topics', repo_type='model', local_dir='models/embeddings')
print('All models restored.')
```

Then run `streamlit run dashboard/app.py`. The dashboard also downloads these models itself when they are missing.

---

## Tests and CI

- 46 pytest test functions across 7 files: `test_insights.py` 10, `test_models.py` 9, `test_preprocessor.py` 7, `test_loader.py` 5, `test_aspect.py` 5, `test_retrieval.py` 5, `test_utils.py` 5.
- Run locally with `pytest tests/ -v`.
- **CI:** `.github/workflows/ci.yml` runs on every push and pull request to `main`. It sets up Python 3.11 on Ubuntu, installs the requirements, runs pytest with coverage (`--cov=src`) and uploads the coverage report to Codecov (non-blocking). The workflow has no deployment step.

## Deployment

- Dashboard: Streamlit Community Cloud, https://customer-feedback-intelligence-amazon.streamlit.app (deployed separately from CI).
- Models: Hugging Face Hub (links above).

---

## Limitations and next steps

- Aspect labels are weak (keyword pseudo-labels), which is why aspect F1 is only 0.35. Manually labelling a few hundred reviews is the obvious next step.
- Retrieval quality was checked on just 10 queries. A larger labelled query set would give a meaningful MRR.
- Sentiment is binary only. Neutral reviews are not modelled.
- The review data has no usable timestamps (100% null in validation), so the trend analysis cannot measure change over time.
- 22% of reviews are BERTopic outliers that belong to no topic.

## Key design decisions

- **LoRA:** trains about 1% of the parameters, so fine-tuning is cheap enough for a laptop GPU or Apple Silicon.
- **Weak supervision for aspects:** no labelled aspect data was available, so keyword pseudo-labels were used (see the limitations above).
- **FAISS + ChromaDB:** FAISS for raw speed, ChromaDB for metadata-filtered search.
- **Groq:** free tier, fast inference and good structured JSON output from Llama 3.1 8B.

## Related projects

- [Company Intelligence Extractor](https://github.com/ravindrareddy-mallireddy/Company-Intelligence-Extractor)
- [Company Intelligence Q&A RAG System](https://github.com/ravindrareddy-mallireddy/Company-Intelligence-Q-A-RAG-System-)

## Author

Ravindra Reddy Mallireddy
MSc Applied AI and Data Science, Southampton Solent University (Distinction, 79.6%)
GitHub: https://github.com/ravindrareddy-mallireddy
LinkedIn: https://linkedin.com/in/ravindrareddy-mallireddy
