# Lab 6B — Embeddings Comparison

This lab compares three different ways to represent text: **TF-IDF**, **GloVe**, and **DistilBERT**.  
The goal is to see how each method ranks similar BBC News articles, and where the methods agree or disagree.

## What I built

In `embeddings_lab.py`, I implemented the full embeddings comparison pipeline:

- Built TF-IDF vectors using `TfidfVectorizer`
- Computed pairwise cosine similarity for TF-IDF
- Loaded pre-trained GloVe word vectors from `data/glove_50k_50d.txt`
- Converted each text into an average GloVe embedding
- Extracted DistilBERT sentence embeddings using Hugging Face Transformers
- Compared top-3 similar texts across TF-IDF, GloVe, and BERT
- Added OOV analysis for the GloVe vocabulary
- Added Challenge Extensions for:
  - L2 normalization and Euclidean distance comparison
  - BERT subword tokenization analysis
  - Retrieval evaluation helper functions

## Dataset

The lab uses the BBC News corpus:

- `data/bbc_news.csv`
  - 1,000 BBC News article snippets
  - 5 categories: business, entertainment, politics, sport, and tech

It also uses:

- `data/glove_50k_50d.txt`
  - 50,000 pre-trained GloVe word vectors
  - 50 dimensions per word vector

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt