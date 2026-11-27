import pandas as pd

from textclf.data import TOXICITY_CATEGORIES, binary_labels, deduplicate, stratified_sample, text_fingerprint


def annotations(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{category: row.get(category, 0.0) for category in TOXICITY_CATEGORIES} for row in rows])


def test_binary_label_is_toxic_when_any_category_has_any_vote():
    frame = annotations([{}, {"insult": 1.0}, {"racism": 3.0, "obscene": 2.0}, {"xenophobia": 1.0}])
    assert binary_labels(frame).tolist() == [0, 1, 1, 1]


def test_deduplicate_keeps_first_occurrence_and_counts_conflicting_groups():
    dataset = pd.DataFrame(
        {
            "text": ["a", " a ", "b", "c", "b", "a"],
            "label": [0, 1, 1, 0, 1, 0],
        },
        index=pd.Index([10, 11, 12, 13, 14, 15], name="row_id"),
    )
    deduplicated, report = deduplicate(dataset)
    assert deduplicated.index.tolist() == [10, 12, 13]
    assert deduplicated.loc[10, "text"] == "a"
    assert (report.rows_before, report.rows_removed, report.rows_after) == (6, 3, 3)
    assert report.duplicate_groups == 2
    assert report.conflicting_groups == 1


def test_stratified_sample_keeps_class_ratio_and_order():
    dataset = pd.DataFrame({"text": [f"t{i}" for i in range(1000)], "label": [1] * 400 + [0] * 600})
    sample = stratified_sample(dataset, 100, seed=0)
    assert len(sample) == 100
    assert sample["label"].sum() == 40
    assert sample.index.is_monotonic_increasing


def test_text_fingerprint_depends_on_content_and_order():
    assert text_fingerprint(pd.Series(["ab", "c"])) != text_fingerprint(pd.Series(["a", "bc"]))
    assert text_fingerprint(pd.Series(["a", "b"])) != text_fingerprint(pd.Series(["b", "a"]))
    assert text_fingerprint(pd.Series(["a", "b"])) == text_fingerprint(pd.Series(["a", "b"]))
