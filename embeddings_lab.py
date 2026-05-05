"""
Module 6 Week B — Lab: Embeddings Comparison

Compare three text representation methods — TF-IDF, GloVe, and
DistilBERT — on the BBC News corpus (5 categories).
"""

import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.metrics.pairwise import euclidean_distances


# ============================================================
# Helpers
# ============================================================

def simple_tokenize(text):
    """Lowercase tokenizer used for GloVe/OOV analysis."""
    return re.findall(r"\b[a-zA-Z0-9']+\b", str(text).lower())


def get_top_k(texts, scores, query_index=None, query_text=None, k=3):
    """Return top-k (text, score) pairs, excluding the query itself."""
    results = []

    for i, score in enumerate(scores):
        if query_index is not None and i == query_index:
            continue

        if query_text is not None and texts[i] == query_text:
            continue

        results.append((texts[i], float(score)))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]


# ============================================================
# Task 1 — TF-IDF
# ============================================================

def build_tfidf(texts):
    """Build TF-IDF representations for a list of texts.

    Returns (tfidf_matrix, vectorizer).
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    return tfidf_matrix, vectorizer


def compute_tfidf_similarity(tfidf_matrix):
    """Compute pairwise cosine similarity from a TF-IDF matrix.

    Returns a numpy array of shape (n, n).
    """
    return sklearn_cosine(tfidf_matrix)


# Extra alias in case tests use this function name
def build_tfidf_similarity_matrix(tfidf_matrix):
    """Alias for compute_tfidf_similarity."""
    return compute_tfidf_similarity(tfidf_matrix)


# ============================================================
# Task 2 — GloVe
# ============================================================

def load_glove(filepath):
    """Load pre-trained GloVe vectors from a text file.

    Returns a dict mapping each word to a numpy array.
    """
    embeddings = {}

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 2:
                continue

            word = parts[0]
            values = parts[1:]

            try:
                vector = np.array(values, dtype=np.float32)
            except ValueError:
                continue

            embeddings[word] = vector

    return embeddings


def text_to_glove(text, embeddings):
    """Compute the average GloVe embedding for a text.

    Skip out-of-vocabulary words. If every word is OOV, return a zero
    vector of shape (50,).
    """
    tokens = simple_tokenize(text)
    vectors = []

    for token in tokens:
        if token in embeddings:
            vectors.append(embeddings[token])

    if len(vectors) == 0:
        return np.zeros(50, dtype=np.float32)

    return np.mean(vectors, axis=0)


def build_glove_matrix(texts, embeddings):
    """Build GloVe document embeddings for all texts."""
    return np.vstack([text_to_glove(text, embeddings) for text in texts])


def compute_glove_similarity(glove_matrix):
    """Compute pairwise cosine similarity for GloVe embeddings."""
    return sklearn_cosine(glove_matrix)


# ============================================================
# Task 3 — DistilBERT
# ============================================================

def extract_bert_embedding(text, tokenizer, model):
    """Extract a sentence embedding from DistilBERT.

    Returns a numpy array of shape (768,).
    """
    import torch

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    # Mean pooling while ignoring padding tokens
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask

    summed_embeddings = masked_embeddings.sum(dim=1)
    token_counts = mask.sum(dim=1).clamp(min=1e-9)

    mean_pooled = summed_embeddings / token_counts

    return mean_pooled.squeeze(0).cpu().numpy()


def build_bert_matrix(texts, tokenizer, model):
    """Build BERT embeddings for all texts."""
    return np.vstack([
        extract_bert_embedding(text, tokenizer, model)
        for text in texts
    ])


def compute_bert_similarity(bert_matrix):
    """Compute pairwise cosine similarity for BERT embeddings."""
    return sklearn_cosine(bert_matrix)


# ============================================================
# Task 4 — Compare similarities
# ============================================================

def compare_similarities(texts, queries, tfidf_sim, glove_embeddings,
                         bert_model, bert_tokenizer):
    """Compare similarity rankings across TF-IDF, GloVe, and BERT.

    For each query, find the top-3 most similar texts under each method,
    excluding the query itself. Return:

        {query_text: {"tfidf": [(text, score), ...],
                      "glove": [(text, score), ...],
                      "bert":  [(text, score), ...]}}
    """
    results = {}

    # Precompute document embeddings once
    glove_matrix = build_glove_matrix(texts, glove_embeddings)
    bert_matrix = build_bert_matrix(texts, bert_tokenizer, bert_model)

    for query in queries:
        query_index = texts.index(query) if query in texts else None

        # TF-IDF: only works directly if query is already inside corpus
        if query_index is not None:
            tfidf_scores = tfidf_sim[query_index]
            tfidf_top = get_top_k(
                texts,
                tfidf_scores,
                query_index=query_index,
                k=3
            )
        else:
            tfidf_top = []

        # GloVe
        query_glove = text_to_glove(query, glove_embeddings).reshape(1, -1)
        glove_scores = sklearn_cosine(query_glove, glove_matrix)[0]
        glove_top = get_top_k(
            texts,
            glove_scores,
            query_index=query_index,
            query_text=query if query_index is None else None,
            k=3
        )

        # BERT
        query_bert = extract_bert_embedding(
            query,
            bert_tokenizer,
            bert_model
        ).reshape(1, -1)

        bert_scores = sklearn_cosine(query_bert, bert_matrix)[0]
        bert_top = get_top_k(
            texts,
            bert_scores,
            query_index=query_index,
            query_text=query if query_index is None else None,
            k=3
        )

        results[query] = {
            "tfidf": tfidf_top,
            "glove": glove_top,
            "bert": bert_top
        }

    return results


# ============================================================
# Task 5 Helper — OOV analysis
# ============================================================

def compute_oov_rate(texts, embeddings):
    """Compute OOV rate for the corpus against GloVe vocabulary."""
    all_tokens = []

    for text in texts:
        all_tokens.extend(simple_tokenize(text))

    if len(all_tokens) == 0:
        return {
            "total_tokens": 0,
            "oov_count": 0,
            "oov_rate": 0.0,
            "top_oov_tokens": []
        }

    oov_tokens = [token for token in all_tokens if token not in embeddings]

    return {
        "total_tokens": len(all_tokens),
        "oov_count": len(oov_tokens),
        "oov_rate": len(oov_tokens) / len(all_tokens),
        "top_oov_tokens": Counter(oov_tokens).most_common(20)
    }


# ============================================================
# Challenge Extension Tier 1
# Embedding Normalization and Euclidean Distance
# ============================================================

def l2_normalize(matrix):
    """L2-normalize each row vector in a matrix."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    norms[norms == 0] = 1.0

    return matrix / norms


def euclidean_top_k(texts, matrix, query_index, k=3):
    """Return top-k nearest texts by Euclidean distance."""
    query_vector = matrix[query_index].reshape(1, -1)
    distances = euclidean_distances(query_vector, matrix)[0]

    ranked = []

    for i, distance in enumerate(distances):
        if i == query_index:
            continue

        ranked.append((texts[i], float(distance)))

    ranked.sort(key=lambda x: x[1])
    return ranked[:k]


def compare_cosine_vs_euclidean(texts, matrix, query_indices, k=3):
    """Compare cosine rankings and Euclidean rankings before/after normalization."""
    normalized_matrix = l2_normalize(matrix)

    cosine_raw = sklearn_cosine(matrix)
    cosine_normalized = sklearn_cosine(normalized_matrix)

    comparison = {}

    for query_index in query_indices:
        comparison[query_index] = {
            "cosine_raw": get_top_k(
                texts,
                cosine_raw[query_index],
                query_index=query_index,
                k=k
            ),
            "cosine_normalized": get_top_k(
                texts,
                cosine_normalized[query_index],
                query_index=query_index,
                k=k
            ),
            "euclidean_raw": euclidean_top_k(
                texts,
                matrix,
                query_index,
                k=k
            ),
            "euclidean_normalized": euclidean_top_k(
                texts,
                normalized_matrix,
                query_index,
                k=k
            )
        }

    return comparison


# ============================================================
# Challenge Extension Tier 2
# Subword Tokenization Analysis
# ============================================================

def analyze_subword_tokenization(texts, tokenizer):
    """Analyze BERT WordPiece tokenization compared to simple word tokens."""
    split_counter = Counter()
    ratios = []

    total_words = 0
    total_subwords = 0

    for text in texts:
        words = simple_tokenize(text)

        if len(words) == 0:
            ratios.append(0.0)
            continue

        text_subword_count = 0

        for word in words:
            subwords = tokenizer.tokenize(word)
            text_subword_count += len(subwords)

            if len(subwords) > 1:
                split_counter[word] += 1

        total_words += len(words)
        total_subwords += text_subword_count
        ratios.append(text_subword_count / len(words))

    average_subwords_per_word = (
        total_subwords / total_words if total_words > 0 else 0.0
    )

    return {
        "average_subwords_per_word": average_subwords_per_word,
        "top_10_split_words": split_counter.most_common(10),
        "per_text_ratios": ratios
    }


# ============================================================
# Challenge Extension Tier 3
# Retrieval Evaluation Harness
# ============================================================

def precision_at_k(ranked_doc_ids, relevant_doc_ids, k):
    """Compute Precision@K."""
    if k <= 0:
        return 0.0

    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_doc_ids)

    return hits / k


def reciprocal_rank(ranked_doc_ids, relevant_doc_ids):
    """Compute reciprocal rank for one query."""
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank

    return 0.0


def rank_documents(query_vector, document_matrix):
    """Rank documents by cosine similarity."""
    scores = sklearn_cosine(query_vector.reshape(1, -1), document_matrix)[0]
    ranked_indices = np.argsort(scores)[::-1]

    return list(ranked_indices)


def evaluate_retrieval(query_vectors, document_matrix, relevance_labels):
    """Evaluate retrieval using RR, P@3, and P@5.

    query_vectors:
        dict mapping query text -> vector

    relevance_labels:
        dict mapping query text -> set of relevant document indices
    """
    rows = []

    for query, query_vector in query_vectors.items():
        relevant_docs = relevance_labels.get(query, set())

        if not relevant_docs:
            continue

        ranked_doc_ids = rank_documents(query_vector, document_matrix)

        rows.append({
            "query": query,
            "rr": reciprocal_rank(ranked_doc_ids, relevant_docs),
            "p@3": precision_at_k(ranked_doc_ids, relevant_docs, 3),
            "p@5": precision_at_k(ranked_doc_ids, relevant_docs, 5)
        })

    return pd.DataFrame(rows)


def summarize_retrieval_metrics(results_df):
    """Summarize retrieval metrics into MRR, mean P@3, and mean P@5."""
    if results_df.empty:
        return {
            "mrr": 0.0,
            "mean_p@3": 0.0,
            "mean_p@5": 0.0
        }

    return {
        "mrr": float(results_df["rr"].mean()),
        "mean_p@3": float(results_df["p@3"].mean()),
        "mean_p@5": float(results_df["p@5"].mean())
    }


# ============================================================
# Main runner
# ============================================================

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load data
    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()
    print(f"Loaded {len(texts)} texts")

    # Task 1: TF-IDF
    result = build_tfidf(texts)
    if result:
        tfidf_matrix, vectorizer = result
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

        tfidf_sim = compute_tfidf_similarity(tfidf_matrix)
        if tfidf_sim is not None:
            print(f"TF-IDF similarity matrix shape: {tfidf_sim.shape}")

    # Task 2: GloVe
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} GloVe vectors")

        sample_emb = text_to_glove(texts[0], glove)
        if sample_emb is not None:
            print(f"Sample GloVe text embedding shape: {sample_emb.shape}")

    # Task 3: DistilBERT
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    sample_bert = extract_bert_embedding(texts[0], tokenizer, model)
    if sample_bert is not None:
        print(f"Sample BERT embedding shape: {sample_bert.shape}")

    # Task 4: Compare
    if result and glove and tfidf_sim is not None:
        queries = [
            df[df["category"] == cat]["text"].iloc[0]
            for cat in df["category"].unique()
        ]

        comparison = compare_similarities(
            texts,
            queries,
            tfidf_sim,
            glove,
            model,
            tokenizer
        )

        if comparison:
            for q in list(comparison.keys())[:2]:
                print(f"\nQuery: {q[:80]}...")
                for method in ["tfidf", "glove", "bert"]:
                    top = comparison[q].get(method, [])
                    print(f"  {method}: {[t[:40] for t, _ in top[:3]]}")

    # Task 5: OOV analysis
    if glove:
        oov_stats = compute_oov_rate(texts, glove)
        print("\nOOV Analysis")
        print(f"Total tokens: {oov_stats['total_tokens']}")
        print(f"OOV count: {oov_stats['oov_count']}")
        print(f"OOV rate: {oov_stats['oov_rate']:.2%}")
        print(f"Top OOV tokens: {oov_stats['top_oov_tokens']}")

    # Challenge Tier 1 example
    if glove:
        glove_matrix = build_glove_matrix(texts, glove)

        challenge_1 = compare_cosine_vs_euclidean(
            texts,
            glove_matrix,
            query_indices=[0, 1, 2, 3, 4],
            k=3
        )

        print("\nChallenge Tier 1 example completed.")
        print(f"Stored rankings for {len(challenge_1)} queries.")

    # Challenge Tier 2 example
    subword_stats = analyze_subword_tokenization(texts[:100], tokenizer)

    print("\nChallenge Tier 2 Subword Analysis")
    print(
        "Average subwords per word:",
        round(subword_stats["average_subwords_per_word"], 3)
    )
    print("Top 10 split words:", subword_stats["top_10_split_words"])

    # Challenge Tier 3 example note:
    #
    # relevance_labels = {
    #     "query text here": {0, 5, 12},
    # }
    #
    # query_vectors = {
    #     "query text here": text_to_glove("query text here", glove),
    # }
    #
    # retrieval_df = evaluate_retrieval(
    #     query_vectors,
    #     glove_matrix,
    #     relevance_labels
    # )
    #
    # print(summarize_retrieval_metrics(retrieval_df))