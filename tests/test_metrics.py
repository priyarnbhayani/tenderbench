from types import SimpleNamespace
import pytest
from scripts.run_full_evaluation import metrics_for_hits, evaluate


def test_partial_recall_and_missing_reference_label():
    hit = SimpleNamespace(chunk=SimpleNamespace(chunk_id="other"))
    scores = metrics_for_hits([hit], {"other": 1}, "reference")
    assert scores["hit_at_3"] == 1
    assert scores["target_hit_at_3"] == 0
    assert scores["recall_at_3"] == 0.5
    assert 0 < scores["ndcg_at_5"] < 1


def test_same_question_in_two_documents(tmp_path, monkeypatch):
    from scripts import run_full_evaluation as runner
    from src.core.pipeline import RFPPipeline
    import pandas as pd

    config = runner.ROOT / "configs" / "settings.yaml"
    pipeline = RFPPipeline(config)
    monkeypatch.setattr(runner, "RFPPipeline", lambda _: pipeline)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(runner, "FIG_DIR", tmp_path / "results" / "figures")
    raw = tmp_path / "data" / "raw" / "tenders"
    labels = tmp_path / "data" / "annotations"
    raw.mkdir(parents=True)
    labels.mkdir()
    rows = []
    for name in ("alpha.txt", "beta.txt"):
        doc = raw / name
        doc.write_text(f"Award criteria for {name} include price and quality.")
        chunk = pipeline.process_documents([doc])["chunks"][0]
        rows.append(dict(qid=name, filename=name, question="What are the award criteria?",
                         answerability="answerable", evidence_chunk_id=chunk.chunk_id,
                         expected_clause="award", risk_weight=1, evidence_page_number=1,
                         evidence_section_title="Award", route_label="cheap"))
    pd.DataFrame(rows).to_csv(labels / "questions_gold.csv", index=False)
    (labels / "relevance_pairs.csv").write_text("qid,chunk_id,label\n")
    evaluate(benchmark_size=2)
    results = pd.read_csv(runner.RESULTS_DIR / "presentation_win_table.csv")
    assert len(results) == 4
    assert (results.target_hit_at_3 == 1).all()
    rows[0]["evidence_chunk_id"] = "missing"
    pd.DataFrame(rows).to_csv(labels / "questions_gold.csv", index=False)
    with pytest.raises(ValueError, match="Missing reference"):
        evaluate(benchmark_size=2)
