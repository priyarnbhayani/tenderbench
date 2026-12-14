from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import re
import pandas as pd

from scripts.build_supervised_assets import build_assets
from src.extraction.requirement_extractor import extract_requirements
from src.analysis.contradiction_detector import detect_contradictions
from src.core.schemas import Chunk
from src.ingestion.document_loader import collect_document_paths

PROCESSED = ROOT / 'data' / 'processed'
ANNOT = ROOT / 'data' / 'annotations'
ANNOT.mkdir(parents=True, exist_ok=True)

QUESTION_BANK = {
    'submission': ['What is the tender submission deadline?','When is the closing date for responses?','How should the bid be submitted?','Is electronic submission required?','Which portal or method is used for submission?','What language should the response use?','Where should the tender response be lodged?','What submission instructions are specified?'],
    'evaluation': ['What are the award criteria?','How are price and quality weighted?','What evaluation methodology is described?','How will the bids be scored?','Is social value part of the evaluation?','What weighting structure is used?','Which qualitative factors matter in award?','How is the contract likely to be assessed?'],
    'eligibility_compliance': ['What are the conditions of participation?','What compliance requirements must suppliers meet?','Are there mandatory qualifications or certifications?','What legal or financial standing is required?','Are there exclusion grounds mentioned?','What evidence of technical ability is required?','What insurance or assurance requirements appear?','Which mandatory rules could disqualify a supplier?'],
    'contact': ['Who should suppliers contact for clarifications?','Is there an enquiry email or phone number?','How can bidders contact the authority?','Where are clarification details listed?','What contact information is provided?','Who is the contracting authority contact?'],
    'value_timeline': ['What is the estimated contract value?','What is the total estimated budget?','How long is the contract duration?','Is there an extension period?','What dates are relevant to the contract timeline?','How many years or months does the contract run?','When is the expected award or start period?','What financial scale is indicated?'],
    'scope_deliverables': ['What is the scope of the tender?','What services or deliverables are required?','What must the supplier provide?','What work package is being procured?','What outputs are expected from the contractor?','Which lots, services, or deliverables are included?','What does the buyer want delivered?','What requirements define the work scope?'],
    'administrative_overview': ['What kind of procurement procedure is this?','Which authority issued the notice?','What administrative information is given?','What is the contract type or procedure name?','Which organisation published the notice?','What is the basic tender metadata?'],
}
UNANSWERABLE_BANK = ['Is there a mandatory site visit date?','What exact mobilisation date is guaranteed?','Which subcontractors are already approved?','Is there a pre-bid conference room number?']


def ensure_assets():
    build_assets()


def build_chunk_labels():
    df = pd.read_csv(PROCESSED / 'labeled_chunks_expanded.csv').copy()
    df['procurement_critical'] = df['clause_label'].isin(['submission', 'evaluation', 'eligibility_compliance']).astype(int)
    df.to_csv(ANNOT / 'chunk_labels.csv', index=False)
    return df


def build_questions(df: pd.DataFrame):
    rows = []
    qid = 1
    for (filename, clause_label), group in df.groupby(['filename', 'clause_label']):
        templates = QUESTION_BANK.get(clause_label, [])
        if not templates:
            continue
        chosen_chunks = group.sort_values(['page_number', 'chunk_id']).head(4)
        for _, chunk in chosen_chunks.iterrows():
            for template in templates[:6]:
                rows.append({
                    'qid': f'TBQ{qid:04d}',
                    'filename': filename,
                    'question': template,
                    'expected_clause': clause_label,
                    'gold_answer': str(chunk['text'])[:280],
                    'answerability': 'answerable',
                    'risk_weight': 5 if clause_label in {'evaluation', 'eligibility_compliance'} else 4 if clause_label == 'submission' else 3 if clause_label in {'value_timeline', 'scope_deliverables'} else 2,
                    'evidence_chunk_id': chunk['chunk_id'],
                    'evidence_page_number': chunk['page_number'],
                    'evidence_section_title': chunk['section_title'],
                    'route_label': chunk['route_label'],
                })
                qid += 1
        rows.append({
            'qid': f'TBQ{qid:04d}',
            'filename': filename,
            'question': UNANSWERABLE_BANK[(qid - 1) % len(UNANSWERABLE_BANK)],
            'expected_clause': clause_label,
            'gold_answer': '',
            'answerability': 'unanswerable',
            'risk_weight': 3,
            'evidence_chunk_id': '',
            'evidence_page_number': -1,
            'evidence_section_title': '',
            'route_label': 'standard',
        })
        qid += 1
    qdf = pd.DataFrame(rows).drop_duplicates(subset=['filename', 'question', 'evidence_chunk_id']).reset_index(drop=True)
    qdf.to_csv(ANNOT / 'questions_gold.csv', index=False)
    return qdf


def lexical_overlap(a: str, b: str) -> int:
    ta = set(re.findall(r'[A-Za-z0-9]+', str(a).lower()))
    tb = set(re.findall(r'[A-Za-z0-9]+', str(b).lower()))
    return len(ta & tb)


def build_relevance_pairs(df: pd.DataFrame, qdf: pd.DataFrame):
    rows = []

    file_rows = {}
    file_clause_rows = {}
    for filename, group in df.groupby('filename'):
        ordered = group.sort_values(['page_number', 'chunk_id']).copy()
        recs = ordered[['chunk_id', 'text', 'clause_label', 'page_number']].to_dict('records')
        file_rows[filename] = recs
        file_clause_rows[filename] = {}
        for clause_label, clause_group in ordered.groupby('clause_label'):
            file_clause_rows[filename][clause_label] = clause_group[['chunk_id', 'text', 'clause_label', 'page_number']].to_dict('records')

    for q in qdf.itertuples(index=False):
        doc_rows = file_rows.get(q.filename, [])
        positive_rows = list(file_clause_rows.get(q.filename, {}).get(q.expected_clause, []))
        if q.answerability == 'unanswerable':
            negatives = doc_rows[:8]
            positives = []
        else:
            positives = positive_rows[:3]
            negatives_pool = [r for r in doc_rows if r['clause_label'] != q.expected_clause]
            scored_negatives = sorted(
                negatives_pool,
                key=lambda r: (-lexical_overlap(q.question, r['text']), r['page_number'], r['chunk_id'])
            )[:8]
            negatives = scored_negatives

        for p in positives:
            rows.append({
                'qid': q.qid,
                'split_group': q.filename,
                'query': q.question,
                'filename': q.filename,
                'chunk_id': p['chunk_id'],
                'text': p['text'],
                'label': 1,
                'relevance_grade': 3,
                'expected_clause': q.expected_clause,
                'answerability': q.answerability,
                'risk_weight': q.risk_weight,
            })
        for n in negatives:
            rows.append({
                'qid': q.qid,
                'split_group': q.filename,
                'query': q.question,
                'filename': q.filename,
                'chunk_id': n['chunk_id'],
                'text': n['text'],
                'label': 0,
                'relevance_grade': 0,
                'expected_clause': q.expected_clause,
                'answerability': q.answerability,
                'risk_weight': q.risk_weight,
            })

    pdf = pd.DataFrame(rows).drop_duplicates(subset=['qid', 'chunk_id', 'label']).reset_index(drop=True)
    pdf.to_csv(ANNOT / 'relevance_pairs.csv', index=False)
    return pdf


def build_extraction_gold(df: pd.DataFrame):
    rows = []
    for filename, group in df.groupby('filename'):
        chunks = [Chunk(chunk_id=r.chunk_id, filename=r.filename, page_number=int(r.page_number), section_title=str(r.section_title), text=str(r.text), metadata={}) for r in group.itertuples()]
        extraction = extract_requirements(chunks)
        for field, value in extraction.fields.items():
            rows.append({'filename': filename, 'field_name': field, 'gold_value': value, 'evidence_count': len(extraction.evidence_map.get(field, [])), 'evidence': json.dumps(extraction.evidence_map.get(field, []))})
    edf = pd.DataFrame(rows)
    edf.to_csv(ANNOT / 'extraction_gold.csv', index=False)
    return edf


def build_contradictions(df: pd.DataFrame):
    rows = []
    for filename, group in df.groupby('filename'):
        chunks = [Chunk(chunk_id=r.chunk_id, filename=r.filename, page_number=int(r.page_number), section_title=str(r.section_title), text=str(r.text), metadata={}) for r in group.itertuples()]
        findings = detect_contradictions(chunks)
        for idx, finding in enumerate(findings, start=1):
            rows.append({'cid': f'{Path(filename).stem}-C{idx:02d}', 'filename': filename, 'field': finding['field'], 'severity': finding['severity'], 'message': finding['message'], 'values': json.dumps(finding['values']), 'citations': json.dumps(finding['citations'])})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(ANNOT / 'contradictions.csv', index=False)
    return cdf


def write_dataset_card(chunk_df, qdf, pair_df, contradiction_df, extraction_df):
    repo_docs = collect_document_paths(ROOT / 'data' / 'raw' / 'tenders', ROOT / 'data' / 'raw' / 'official_corpus' / 'documents')
    summary = {
        'documents': int(chunk_df['filename'].nunique()),
        'training_eval_documents_total': int(chunk_df['filename'].nunique()),
        'source_documents_total': int(len(repo_docs)),
        'real_pdf_documents': int(sum(1 for p in repo_docs if p.suffix.lower() == '.pdf')),
        'archived_html_documents': int(sum(1 for p in repo_docs if p.suffix.lower() in {'.html', '.htm'})),
        'chunk_labels': int(len(chunk_df)),
        'questions_gold': int(len(qdf)),
        'relevance_pairs': int(len(pair_df)),
        'contradictions': int(len(contradiction_df)),
        'extraction_gold_rows': int(len(extraction_df)),
        'answerable_questions': int((qdf['answerability'] == 'answerable').sum()),
        'unanswerable_questions': int((qdf['answerability'] == 'unanswerable').sum()),
        'primary_dataset_mode': 'full_repo_trainable_corpus',
        'notes': 'Built from the full trainable repo corpus. Includes the packaged PDFs plus archived official HTML procurement documents. Helper README files are excluded.',
    }
    (ANNOT / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    card = f"""# TenderBench-Lite Dataset Card

This bundled benchmark is a repo-corpus training pack built from the local TenderBench corpus. It combines manual seed labels from the 5 packaged PDF tenders with weakly supervised labels generated from the broader archived procurement corpus.

## Included assets
- Documents: {summary['documents']}
- Source documents total: {summary['source_documents_total']}
- Chunk labels: {summary['chunk_labels']}
- Gold questions: {summary['questions_gold']}
- Relevance pairs: {summary['relevance_pairs']}
- Contradiction rows: {summary['contradictions']}
- Extraction gold rows: {summary['extraction_gold_rows']}

## Notes
- Question and relevance assets are semi-automatic and should be manually reviewed before public release.
- Manual seed labels still come from the original 5 packaged PDFs, while the broader repo corpus contributes weak-label supervision.
- High-risk procurement categories receive higher risk weights in evaluation.
"""
    (ROOT / 'docs' / 'dataset_card.md').write_text(card, encoding='utf-8')


def main():
    ensure_assets()
    chunk_df = build_chunk_labels()
    qdf = build_questions(chunk_df)
    pair_df = build_relevance_pairs(chunk_df, qdf)
    contradiction_df = build_contradictions(chunk_df)
    extraction_df = build_extraction_gold(chunk_df)
    write_dataset_card(chunk_df, qdf, pair_df, contradiction_df, extraction_df)
    print((ANNOT / 'dataset_summary.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
