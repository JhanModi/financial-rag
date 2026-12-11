import math

import pytest

from filings_rag.bm25 import BM25Index, tokenize

# --- tokenizing --------------------------------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords_and_single_letters():
    assert tokenize("What was Apple’s R&D in fiscal 2024?") == ["apple", "fiscal", "2024"]


def test_tokenize_folds_plurals():
    assert tokenize("Inventories employees sales business status") == [
        "inventory",
        "employee",
        "sale",
        "business",
        "status",
    ]


def test_tokenize_keeps_numbers_whole():
    assert tokenize("$31,370 | 2024: 1.5%") == ["31370", "2024", "1.5"]


# --- scoring -----------------------------------------------------------------------------------


def test_scores_follow_the_bm25_formula():
    index = BM25Index(["revenue grew", "revenue fell sharply", "costs fell"], k1=1.2, b=0.75)
    [(doc, score)] = index.search("grew", n=5)
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / ((2 + 3 + 2) / 3))
    assert doc == 0
    assert score == pytest.approx(idf * 1 * (1.2 + 1) / (1 + norm))


def test_a_rare_word_outweighs_a_common_one():
    index = BM25Index(["revenue growth", "revenue decline", "goodwill growth"])
    assert index.search("revenue goodwill", n=3)[0][0] == 2


def test_repeating_a_word_helps_less_and_less():
    index = BM25Index(["cloud", "cloud cloud", "cloud cloud cloud", "other words"], k1=1.2, b=0)
    scores = dict(index.search("cloud", n=5))
    assert scores[0] < scores[1] < scores[2] < (1.2 + 1) * index.idf["cloud"]
    assert scores[1] - scores[0] > scores[2] - scores[1]  # the 2nd use adds more than the 3rd


def test_long_documents_are_penalized():
    index = BM25Index(["cloud revenue", "cloud " + "filler " * 20])
    assert [doc for doc, _ in index.search("cloud", n=2)] == [0, 1]


def test_no_shared_word_scores_nothing():
    assert BM25Index(["revenue grew"]).search("zebra", n=5) == []
    assert BM25Index([]).search("cloud", n=5) == []


def test_n_limits_results_and_ties_go_to_the_earlier_document():
    index = BM25Index(["cloud", "cloud", "cloud"])
    assert [doc for doc, _ in index.search("cloud", n=2)] == [0, 1]


def test_a_word_repeated_in_the_question_counts_once():
    index = BM25Index(["cloud revenue", "other words"])
    assert index.search("cloud cloud", n=1) == index.search("cloud", n=1)
