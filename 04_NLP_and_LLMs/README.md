# 04_NLP_and_LLMs

Notebooks covering text vectorization, spam classification, and Gemini LLM integration:

- **`Spam_Classification/`** — `spam_classification_naive_bayes.ipynb` + `spam.csv` (`CountVectorizer`, `TfidfVectorizer`, `MultinomialNB`)
- **`Gemini_LLM/`** — Gemini API basics, combined ML + LLM spam classifier, saved `model.pkl`, and inference test notebook.

> **API Key Setup:** Set `GOOGLE_API_KEY` in your environment before running the Gemini notebooks:
> ```powershell
> $env:GOOGLE_API_KEY = "your-api-key-here"
> ```
