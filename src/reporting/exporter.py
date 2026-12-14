from __future__ import annotations
import pandas as pd

from src.core.schemas import QAResponse, ExtractionResult, RiskItem
from src.utils.io import ensure_dir, save_json


def export_artifacts(
    output_dir: str,
    qa_response: QAResponse | None,
    extraction: ExtractionResult,
    risks: list[RiskItem],
    corpus_summary: dict | None = None,
) -> dict:
    out = ensure_dir(output_dir)
    paths = {}

    extraction_path = out / "requirements.json"
    save_json(extraction_path, extraction.model_dump())
    paths["requirements_json"] = str(extraction_path)

    risks_df = pd.DataFrame([r.model_dump() for r in risks])
    risks_csv = out / "risks.csv"
    risks_df.to_csv(risks_csv, index=False)
    paths["risks_csv"] = str(risks_csv)

    req_df = pd.DataFrame([{"field": k, "value": v} for k, v in extraction.fields.items()])
    req_csv = out / "requirements.csv"
    req_df.to_csv(req_csv, index=False)
    paths["requirements_csv"] = str(req_csv)

    if qa_response:
        qa_path = out / "last_answer.json"
        save_json(qa_path, qa_response.model_dump())
        paths["last_answer_json"] = str(qa_path)

    if corpus_summary:
        corpus_path = out / "corpus_summary.json"
        save_json(corpus_path, corpus_summary)
        paths["corpus_summary_json"] = str(corpus_path)

    xlsx_path = out / "analysis_bundle.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        req_df.to_excel(writer, sheet_name="requirements", index=False)
        risks_df.to_excel(writer, sheet_name="risks", index=False)
        if qa_response:
            qa_df = pd.DataFrame({
                "question": [qa_response.question],
                "answer": [qa_response.answer],
                "confidence": [qa_response.confidence],
                "answer_type": [qa_response.answer_type],
            })
            qa_df.to_excel(writer, sheet_name="qa", index=False)
    paths["analysis_bundle_xlsx"] = str(xlsx_path)

    summary_md = out / "summary_report.md"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# RFP Analysis Summary\n\n")
        if corpus_summary:
            f.write("## Corpus Summary\n")
            for k, v in corpus_summary.items():
                f.write(f"- **{k}**: {v}\n")
            f.write("\n")
        f.write("## Extracted Requirements\n")
        for k, v in extraction.fields.items():
            f.write(f"- **{k}**: {v}\n")
        f.write(f"\n- **completeness_score**: {extraction.completeness_score}\n")
        f.write("\n## Risks\n")
        for r in risks:
            f.write(f"- **{r.category}** ({r.severity}): {r.message}\n")
        if qa_response:
            f.write("\n## Last QA Response\n")
            f.write(f"**Question**: {qa_response.question}\n\n")
            f.write(f"**Answer**: {qa_response.answer}\n\n")
            f.write("**Citations**:\n")
            for cite in qa_response.citations:
                f.write(f"- {cite.filename} | page {cite.page} | {cite.chunk_id}\n")
    paths["summary_markdown"] = str(summary_md)

    return paths
