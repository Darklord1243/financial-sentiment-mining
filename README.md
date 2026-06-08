# Financial Sentiment Mining

Classical text-mining pipeline for **financial news sentiment** using the [Financial PhraseBank](https://huggingface.co/datasets/financial_phrasebank) corpus (75% annotator agreement split).

Built for **XJCO2121 Data Mining** — demonstrates end-to-end NLP workflow: data loading, TF-IDF feature extraction, supervised classification, model interpretation, and critical analysis of failure cases.

## Highlights

- **Domain-specific dataset** — expert-annotated financial sentences (negative / neutral / positive)
- **Reproducible sklearn pipeline** — TF-IDF (5,000 features) + logistic regression, stratified 80/20 split
- **~80% test accuracy** on held-out data
- **Interpretability** — top weighted terms per sentiment class with coefficient visualisation
- **Honest limitations** — stress-test on a multi-clause sentence where lexical polarity diverges from investor-facing meaning

## Results (test set)

| Metric | Value |
|--------|-------|
| Accuracy | 0.80 |
| Weighted F1 | 0.78 |

Class imbalance is visible in per-class recall (neutral dominates the corpus). The notebook discusses what this means for real-world deployment.

## Project structure

```
financial-sentiment-mining/
├── Financial_Sentiment_Mining.ipynb   # Main analysis notebook
├── docs/
│   └── presentation.html              # Slide deck for project demo
├── requirements.txt
└── README.md
```

## Quick start

```bash
# Create environment (Anaconda recommended)
conda create -n data_mining python=3.11 -y
conda activate data_mining
pip install -r requirements.txt

# Launch notebook
jupyter notebook Financial_Sentiment_Mining.ipynb
```

The dataset is fetched automatically from Hugging Face on first run (~3,453 sentences). No manual download required.

## Tech stack

- Python · pandas · scikit-learn
- Hugging Face `datasets`
- matplotlib · seaborn

## Presentation

Open `docs/presentation.html` in a browser for the project slide deck.

## CV / portfolio note

This project shows applied data mining skills: feature engineering choices with justification, evaluation metrics, visual interpretation, and awareness of model limitations — not just a high-level API call.
