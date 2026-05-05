"""
Module 6 Week B — Stretch: Embedding Space Explorer

This script creates two embedding visualizations:

1. Word-level GloVe visualization:
   - 200 selected words
   - 5 semantic categories
   - GloVe 50-dimensional vectors reduced to 2D with t-SNE

2. Document-level DistilBERT visualization:
   - 20 BBC News articles
   - At least 3 articles per BBC category
   - DistilBERT 768-dimensional embeddings reduced to 2D with t-SNE
"""

import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from transformers import AutoModel, AutoTokenizer


OUTPUT_DIR = "outputs"
GLOVE_PATH = "data/glove_50k_50d.txt"
BBC_PATH = "data/bbc_news.csv"


WORD_CATEGORIES = {
    "countries": [
        "jordan", "egypt", "france", "germany", "italy", "spain", "china", "japan",
        "india", "brazil", "canada", "australia", "russia", "turkey", "iraq",
        "syria", "lebanon", "america", "britain", "ireland", "mexico", "sweden",
        "norway", "denmark", "finland", "poland", "greece", "morocco", "tunisia",
        "algeria", "pakistan", "iran", "israel", "palestine", "qatar", "kuwait",
        "oman", "yemen", "sudan", "libya"
    ],
    "sports": [
        "football", "soccer", "basketball", "tennis", "cricket", "rugby", "golf",
        "baseball", "hockey", "boxing", "running", "cycling", "swimming", "coach",
        "player", "team", "match", "league", "goal", "score", "stadium", "tournament",
        "champion", "medal", "race", "athlete", "referee", "season", "defeat",
        "victory", "manager", "fans", "club", "final", "semi-final", "training",
        "fitness", "injury", "striker", "defender"
    ],
    "business": [
        "market", "stock", "shares", "profit", "loss", "bank", "banks", "finance",
        "financial", "economy", "economic", "investment", "investor", "trade",
        "trading", "company", "companies", "business", "industry", "sales",
        "revenue", "growth", "inflation", "prices", "price", "tax", "budget",
        "debt", "loan", "cash", "currency", "dollar", "euro", "oil", "exports",
        "imports", "consumer", "retail", "merger", "earnings"
    ],
    "technology": [
        "computer", "software", "hardware", "internet", "web", "website", "online",
        "digital", "technology", "tech", "mobile", "phone", "phones", "network",
        "networks", "data", "database", "server", "cloud", "security", "cyber",
        "robot", "robots", "ai", "algorithm", "programming", "code", "application",
        "apps", "device", "devices", "chip", "chips", "email", "broadband",
        "wireless", "download", "browser", "gaming", "console"
    ],
    "emotions": [
        "happy", "sad", "angry", "fear", "afraid", "joy", "love", "hate", "hope",
        "worry", "worried", "calm", "excited", "nervous", "proud", "shame",
        "guilt", "surprise", "confused", "relief", "lonely", "grief", "anxiety",
        "stress", "peace", "pain", "pleasure", "trust", "doubt", "confidence",
        "jealous", "kindness", "anger", "happiness", "sadness", "emotion",
        "emotional", "smile", "cry", "laugh"
    ],
}


ANNOTATED_WORDS = {
    "jordan", "france", "china",
    "football", "tennis",
    "market", "bank",
    "computer", "internet",
    "happy", "angry"
}


def load_glove_subset(filepath, needed_words):
    """Load only selected GloVe words to save memory."""
    needed_words = set(needed_words)
    embeddings = {}

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) < 2:
                continue

            word = parts[0]

            if word in needed_words:
                vector = np.array(parts[1:], dtype=np.float32)
                embeddings[word] = vector

            if len(embeddings) == len(needed_words):
                break

    return embeddings


def reduce_tsne(matrix, perplexity=30, random_state=42):
    """Reduce vectors to 2D using t-SNE."""
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )

    return tsne.fit_transform(matrix)


def plot_word_embeddings():
    """Create 2D GloVe word embedding visualization."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    selected_words = []
    word_labels = []

    for category, words in WORD_CATEGORIES.items():
        for word in words:
            selected_words.append(word)
            word_labels.append(category)

    glove = load_glove_subset(GLOVE_PATH, selected_words)

    final_words = []
    final_labels = []
    vectors = []

    for word, label in zip(selected_words, word_labels):
        if word in glove:
            final_words.append(word)
            final_labels.append(label)
            vectors.append(glove[word])

    vectors = np.vstack(vectors)

    coordinates = reduce_tsne(vectors, perplexity=30)

    plt.figure(figsize=(14, 10))

    categories = sorted(set(final_labels))

    for category in categories:
        idx = [i for i, label in enumerate(final_labels) if label == category]
        plt.scatter(
            coordinates[idx, 0],
            coordinates[idx, 1],
            label=category,
            alpha=0.75,
            s=60,
        )

    for word, x, y in zip(final_words, coordinates[:, 0], coordinates[:, 1]):
        if word in ANNOTATED_WORDS:
            plt.annotate(
                word,
                (x, y),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9,
            )

    plt.title("GloVe Word Embedding Space — 200 Words Reduced with t-SNE")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, "glove_words_tsne.png")
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved word embedding plot to {output_path}")
    print(f"Plotted {len(final_words)} words.")


def clean_short_label(text, max_chars=30):
    """Create short article label for annotations."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text[:max_chars] + "..." if len(text) > max_chars else text


def extract_bert_embedding(text, tokenizer, model):
    """Extract mean-pooled DistilBERT embedding."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask

    summed = masked_embeddings.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)

    mean_pooled = summed / counts

    return mean_pooled.squeeze(0).cpu().numpy()


def select_articles(df):
    """
    Select 20 BBC articles with at least 3 per category.

    BBC has 5 categories, so we take 4 articles from each category.
    """
    selected = []

    for category in sorted(df["category"].unique()):
        group = df[df["category"] == category].head(4)
        selected.append(group)

    return pd.concat(selected, ignore_index=True)


def plot_document_embeddings():
    """Create 2D DistilBERT document embedding visualization."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(BBC_PATH)
    selected_df = select_articles(df)

    texts = selected_df["text"].astype(str).tolist()
    categories = selected_df["category"].astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    embeddings = []

    for i, text in enumerate(texts, start=1):
        print(f"Embedding article {i}/{len(texts)}")
        embeddings.append(extract_bert_embedding(text, tokenizer, model))

    embeddings = np.vstack(embeddings)

    coordinates = reduce_tsne(embeddings, perplexity=5)

    plt.figure(figsize=(14, 10))

    unique_categories = sorted(set(categories))

    for category in unique_categories:
        idx = [i for i, label in enumerate(categories) if label == category]
        plt.scatter(
            coordinates[idx, 0],
            coordinates[idx, 1],
            label=category,
            alpha=0.8,
            s=90,
        )

    for i, (x, y) in enumerate(coordinates):
        label = f"{categories[i]}: {clean_short_label(texts[i], 25)}"
        plt.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    plt.title("BBC News DistilBERT Document Embedding Space — 20 Articles Reduced with t-SNE")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, "bert_documents_tsne.png")
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved document embedding plot to {output_path}")


def main():
    print("Creating GloVe word embedding visualization...")
    plot_word_embeddings()

    print("\nCreating DistilBERT document embedding visualization...")
    plot_document_embeddings()

    print("\nDone.")


if __name__ == "__main__":
    main()