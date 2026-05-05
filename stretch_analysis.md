# Stretch 6B-S1 — Embedding Space Explorer Analysis

## Approach

For this stretch assignment, I built two embedding-space visualizations.

First, I selected 200 GloVe words and grouped them into five semantic categories: countries, sports, business, technology, and emotions. I chose these categories because they are broad enough to show clear semantic separation, but they also overlap with common BBC News topics such as politics, sport, business, and technology.

Second, I selected 20 BBC News articles from `data/bbc_news.csv`, using 4 articles from each category: business, entertainment, politics, sport, and tech. I encoded each article using DistilBERT mean-pooled embeddings.

For both visualizations, I used t-SNE to reduce the embeddings to 2D. I chose t-SNE because it is strong at preserving local neighborhood structure, which makes it useful for seeing clusters of semantically similar words or documents.

## Word Embedding Visualization

The GloVe word plot shows that words from the same semantic category tend to appear near each other. Sports words such as `football`, `tennis`, `team`, and `match` form a visible neighborhood. Business terms such as `market`, `bank`, `profit`, and `investment` also cluster together because they appear in similar financial contexts.

Technology words such as `computer`, `internet`, `software`, and `network` form another group. Countries are also grouped together because they share similar geopolitical usage patterns in text. Emotion words are more spread out than the other groups, which makes sense because emotions can appear in many different contexts, not only one topic.

One interesting pattern is that some words can sit between categories. For example, words like `network` may be close to technology but could also appear in business or media contexts. This shows that embeddings capture usage patterns rather than fixed dictionary definitions.

## Document Embedding Visualization

The DistilBERT document plot shows how BBC News articles organize by topic. Sport articles tend to cluster together because they share contextual patterns involving teams, managers, matches, players, and competitions. Business articles also tend to group together through words and contexts related to markets, companies, profits, and economic activity.

Tech articles are often close to each other, especially when they discuss phones, internet, software, or digital services. Politics and entertainment can sometimes be more spread out because their topics are broad and may overlap with other categories. For example, a political article about media regulation or public figures may be closer to entertainment or business than to another politics article.

## Overall Analysis

The two plots show the difference between word-level and document-level embedding spaces. GloVe organizes individual words by the contexts where those words usually appear. DistilBERT organizes full documents by contextual meaning across the whole article.

The word-level plot is easier to interpret because each point is a single word with a known category. The document-level plot is more complex because each article contains many topics, names, and events. Still, the article clusters show that DistilBERT captures meaningful category-level structure in the BBC corpus.

Overall, the embedding space reveals that semantic similarity is not only about exact word overlap. Words and documents can be close together because they are used in similar contexts, even when they do not share the same exact terms.