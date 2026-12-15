"""Describe discovered clusters with comparable class-based TF–IDF."""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def themes(rows, matrix, labels):
    clusters = sorted(set(labels) - {-1})
    if not clusters:
        return []
    indices = {int(label): np.flatnonzero(labels == label) for label in clusters}
    documents = [" ".join(rows[i]["context"] for i in idx) for idx in indices.values()]
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        counts = vectorizer.fit_transform(documents)
    except ValueError:
        return []
    words = vectorizer.get_feature_names_out()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    idf = np.log1p(lengths.mean() / np.asarray(counts.sum(axis=0)).ravel())
    descriptions = []
    all_businesses = {row["business_id"] for row in rows}
    for doc, (label, idx) in enumerate(indices.items()):
        terms = counts[doc].tocoo()
        weights = terms.data / max(lengths[doc], 1) * idf[terms.col]
        top = sorted(zip(terms.col, weights), key=lambda p: (-p[1], words[p[0]]))[:8]
        phrases = Counter(rows[i]["aspect"].casefold() for i in idx)
        vectors = matrix[idx]
        centre = vectors.mean(axis=0)
        closest = sorted(
            range(len(idx)), key=lambda j: (-float(vectors[j] @ centre), rows[idx[j]]["id"])
        )
        examples, businesses = [], set()
        for j in closest:
            item = rows[idx[j]]
            if item["business_id"] not in businesses:
                examples.append(item)
                businesses.add(item["business_id"])
            if len(examples) == 3:
                break
        n_businesses = len({rows[i]["business_id"] for i in idx})
        keywords = [str(words[col]) for col, _ in top]
        common = [phrase for phrase, _ in sorted(phrases.items(), key=lambda p: (-p[1], p[0]))[:8]]
        descriptions.append(
            {
                "cluster": label,
                "aspects": len(idx),
                "prevalence": len(idx) / len(rows),
                "businesses": n_businesses,
                "business_coverage": n_businesses / len(all_businesses),
                "keywords": keywords,
                "aspect_phrases": common,
                "representatives": examples,
                "automatic_label": " / ".join(common[:3]),
                "automatic_description": (
                    f"Common extracted phrases include {', '.join(common[:4])}. "
                    f"Distinctive context terms include {', '.join(keywords[:4])}."
                ),
                "human_verified": False,
            }
        )
    return descriptions
