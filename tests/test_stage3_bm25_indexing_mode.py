"""Regression tests for ADR 0004 G6: per-level BM25 index building in stage3."""

import json
import pickle

from hypermem.main.stage3_hypergraph_index import build_bm25_index_for_single_conv
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STEMMER = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))

_HYPERGRAPH = {
    "facts": {"f1": {"content": "The user runs marathons."}},
    "episodes": {"e1": {"subject": "Marathon training", "summary": "Training update"}},
    "topics": {"t1": {"title": "Marathon training", "summary": "Ongoing training topic"}},
}


def _write_hypergraph(tmp_path):
    data_dir = tmp_path / "hypergraphs"
    data_dir.mkdir()
    (data_dir / "hypergraph_conv_0.json").write_text(json.dumps(_HYPERGRAPH))
    return data_dir


def test_pooled_mode_produces_single_bm25(tmp_path):
    data_dir = _write_hypergraph(tmp_path)
    bm25_dir = tmp_path / "bm25_index"
    bm25_dir.mkdir()

    success, status = build_bm25_index_for_single_conv(
        conv_id=0,
        data_dir=data_dir,
        bm25_save_dir=bm25_dir,
        stemmer=STEMMER,
        stop_words=STOP_WORDS,
        skip_existing=False,
        indexing_mode="pooled",
    )
    assert success and status == "completed"

    with open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb") as f:
        index_data = pickle.load(f)

    assert index_data["indexing_mode"] == "pooled"
    assert index_data["bm25"] is not None
    assert len(index_data["docs"]) == 3


def test_per_level_mode_produces_separate_bm25_indices(tmp_path):
    data_dir = _write_hypergraph(tmp_path)
    bm25_dir = tmp_path / "bm25_index"
    bm25_dir.mkdir()

    success, status = build_bm25_index_for_single_conv(
        conv_id=0,
        data_dir=data_dir,
        bm25_save_dir=bm25_dir,
        stemmer=STEMMER,
        stop_words=STOP_WORDS,
        skip_existing=False,
        indexing_mode="per_level",
    )
    assert success and status == "completed"

    with open(bm25_dir / "hypergraph_bm25_index_conv_0.pkl", "rb") as f:
        index_data = pickle.load(f)

    assert index_data["indexing_mode"] == "per_level"
    assert set(index_data["bm25_by_type"].keys()) == {"fact", "episode", "topic"}
    assert len(index_data["docs_by_type"]["topic"]) == 1
    assert len(index_data["docs_by_type"]["episode"]) == 1
    assert len(index_data["docs_by_type"]["fact"]) == 1
