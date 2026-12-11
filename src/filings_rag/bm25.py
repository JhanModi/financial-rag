"""Keyword search: Okapi BM25 over the chunks, in plain Python.

Dense retrieval matches meaning, BM25 matches words. A question that names a table row
("inventories", "research and development") finds chunks containing those words, where the
embeddings of number-heavy table chunks all look alike.

Scoring follows Lucene's BM25:

    score(q, d) = sum over terms t of q:  idf(t) * tf * (k1 + 1) / (tf + norm(d))
    norm(d)     = k1 * (1 - b + b * len(d) / avg_len)
    idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))

tf is how often t occurs in d, df how many of the N documents contain t. k1 caps how much
repeating a word helps, and b how much long documents are penalized. The corpus is a few
thousand chunks, so an inverted index in memory scores a question in milliseconds.
"""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict

# Words that carry no meaning in a question. IDF would shrink them anyway, but a question is
# half function words, and each one would add a little score to almost every chunk.
STOPWORDS = frozenset(
    """
    a about above after all also an and any are as at be because been before being below
    between both but by can could did do does doing during each for from further had has have
    having how if in into is it its itself many more most much no nor not of off on once only or
    other our ours out over own per same should so some such than that the their theirs them then
    there these they this those through to too under until up very was we were what when where
    which while who whom why will with would you your
    """.split()
)

# A number with its thousands separators and decimals ("31,370", "1.5"), or a run of letters.
_TOKEN = re.compile(r"\d[\d,.]*\d|\d|[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without stopwords, with plurals folded to the singular.

    "$31,370" becomes "31370", so a figure matches however it's punctuated. Folding plurals
    ("inventories" -> "inventory", "employees" -> "employee") lets a question's wording match
    a filing's without a stemming library. Single letters ("s" from "Apple's") are dropped.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    tokens = []
    for token in _TOKEN.findall(text):
        if token[0].isdigit():
            tokens.append(token.replace(",", ""))
        elif len(token) > 1 and token not in STOPWORDS:
            tokens.append(_singular(token))
    return tokens


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


class BM25Index:
    """An inverted index over a list of texts. Search returns (position in the list, score)."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for doc, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((doc, tf))
        n = len(texts)
        self.avg_length = max(sum(self.lengths) / n, 1.0) if n else 1.0
        self.idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        """The n best-scoring documents, best first. Only documents sharing a word score."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):  # a word repeated in the question counts once
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc] / self.avg_length)
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        # Ties go to the earlier document, so results don't depend on dict order.
        return heapq.nlargest(n, scores.items(), key=lambda item: (item[1], -item[0]))
