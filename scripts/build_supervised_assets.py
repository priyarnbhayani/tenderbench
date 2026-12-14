from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import re
import pandas as pd

from src.ingestion.document_loader import collect_document_paths, parse_document
from src.ingestion.chunker import build_chunks
from src.training.clause_classifier import add_label_views
from src.utils.text_utils import guess_section_title, normalize_whitespace

RAW_DIR = ROOT / 'data' / 'raw' / 'tenders'
OFFICIAL_DIR = ROOT / 'data' / 'raw' / 'official_corpus' / 'documents'
PROC_DIR = ROOT / 'data' / 'processed'
SEED_PATH = PROC_DIR / 'labeled_chunks_seed.csv'

LABEL_RULES = {
    'submission': ['submission', 'deadline', 'closing date', 'responses by', 'submitted electronically', 'portal', 'submission address', 'language'],
    'evaluation': ['award criteria', 'weighting', 'quality', 'price', 'social value', 'evaluation', 'score'],
    'eligibility_compliance': ['conditions of participation', 'eligibility', 'technical ability', 'financial', 'insurance', 'must', 'shall', 'mandatory', 'disqual'],
    'contact': ['email', 'contact', 'authority', 'telephone', 'clarification'],
    'value_timeline': ['estimated value', 'value', 'duration', 'years', 'months', 'contract dates', 'extension', 'award decision date'],
    'scope_deliverables': ['scope', 'services', 'works', 'deliverables', 'supplier', 'framework', 'requirements'],
    'administrative_overview': ['notice', 'procedure', 'type of contract', 'nuts', 'cpv', 'publication', 'procurement', 'contracting authority'],
}

FIELD_PATTERNS = {
    'contains_deadline': re.compile(r'(deadline|closing date|responses by|submission date|award decision date)', re.I),
    'contains_portal_or_email': re.compile(r'(https?://|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|portal|electronically)', re.I),
    'contains_evaluation': re.compile(r'(award criteria|weighting|quality|price|social value|evaluation)', re.I),
    'contains_eligibility': re.compile(r'(eligibility|conditions of participation|technical ability|financial|insurance|compliance|mandatory)', re.I),
    'contains_value_or_duration': re.compile(r'(estimated value|value|£|€|\$|years|months|duration|extension)', re.I),
}

QUESTION_TEMPLATES = {
    'submission': ['What is the submission deadline?','How should the tender be submitted?','Is electronic submission required?','What language should the response use?'],
    'evaluation': ['What are the award criteria?','How are quality and price weighted?','What scoring approach is described?','How will bids be evaluated?'],
    'eligibility_compliance': ['What are the conditions of participation?','What compliance requirements must bidders meet?','Are there mandatory qualifications or certifications?','What legal or financial capacity is required?'],
    'contact': ['Who is the contact for clarifications?','Is there an email or phone number for enquiries?'],
    'value_timeline': ['What is the estimated contract value?','What is the contract duration?','Is an extension period mentioned?','What dates are relevant to the contract timeline?'],
    'scope_deliverables': ['What is the scope of the tender?','What services or deliverables are required?','What does the supplier need to provide?'],
    'administrative_overview': ['What kind of procurement procedure is this?','Which authority issued the notice?','What basic administrative information is provided?'],
}

RISK_WEIGHTS = {
    'submission': 4,
    'evaluation': 5,
    'eligibility_compliance': 5,
    'contact': 2,
    'value_timeline': 3,
    'scope_deliverables': 3,
    'administrative_overview': 1,
}


def sentence_units(page_text: str, filename: str, page_number: int):
    parts = [normalize_whitespace(x) for x in re.split(r'\n+|(?<=[.!?])\s+', page_text) if x.strip()]
    rows = []
    buffer = []
    idx = 1
    for part in parts:
        if len(part.split()) < 5:
            buffer.append(part)
            continue
        text = ' '.join(buffer + [part]).strip()
        buffer = []
        if len(text.split()) < 6:
            continue
        rows.append({'chunk_id': f'{filename}-p{page_number}-s{idx}','filename': filename,'page_number': page_number,'section_title': guess_section_title(text),'text': text,'unit_type': 'sentence_window'})
        idx += 1
    return rows


def score_label(text: str):
    lowered = text.lower()
    scores = {label: sum(1 for kw in kws if kw in lowered) for label, kws in LABEL_RULES.items()}
    best_label = max(scores, key=scores.get)
    if scores[best_label] <= 0:
        return None, scores
    if scores.get('evaluation', 0) and 'award criteria' in lowered:
        return 'evaluation', scores
    if scores.get('submission', 0) and ('deadline' in lowered or 'closing date' in lowered):
        return 'submission', scores
    return best_label, scores


def apply_field_flags(df: pd.DataFrame) -> pd.DataFrame:
    for col, pattern in FIELD_PATTERNS.items():
        df[col] = df['text'].fillna('').apply(lambda x: int(bool(pattern.search(str(x)))))
    return df


def _load_repo_pages():
    pages = []
    document_paths = collect_document_paths(RAW_DIR, OFFICIAL_DIR)
    for path in document_paths:
        try:
            pages.extend(parse_document(path))
        except Exception:
            continue
    return pages, document_paths


def build_assets():
    pages, document_paths = _load_repo_pages()
    sentence_rows = []
    for page in pages:
        sentence_rows.extend(sentence_units(page.text, page.filename, page.page_number))
    sentence_df = pd.DataFrame(sentence_rows)

    chunk_rows = []
    chunks = build_chunks(pages, chunk_size_words=50, chunk_overlap_words=10)
    for c in chunks:
        chunk_rows.append({'chunk_id': c.chunk_id,'filename': c.filename,'page_number': c.page_number,'section_title': c.section_title,'text': c.text,'unit_type': 'dense_chunk'})
    chunk_df = pd.DataFrame(chunk_rows)

    seed_df = pd.read_csv(SEED_PATH)
    seed_df['unit_type'] = 'manual_seed'
    seed_df['label_source'] = 'manual_seed'

    combined = pd.concat([
        sentence_df[['chunk_id', 'filename', 'page_number', 'section_title', 'text', 'unit_type']],
        chunk_df[['chunk_id', 'filename', 'page_number', 'section_title', 'text', 'unit_type']],
    ], ignore_index=True)
    combined['clause_label'] = None
    combined['label_source'] = 'rule_bootstrap_repo'

    labels, raw_scores = [], []
    for text in combined['text'].fillna(''):
        label, scores = score_label(text)
        labels.append(label)
        raw_scores.append(scores)
    combined['clause_label'] = labels
    combined['raw_rule_scores'] = [json.dumps(s) for s in raw_scores]
    combined = combined[combined['clause_label'].notna()].copy()
    combined['risk_level'] = combined['clause_label'].map(lambda x: 'high' if x in {'evaluation', 'eligibility_compliance'} else 'medium' if x in {'submission', 'value_timeline'} else 'low')

    keep_cols = ['chunk_id', 'filename', 'page_number', 'section_title', 'text', 'clause_label', 'risk_level', 'label_source', 'unit_type']
    expanded = pd.concat([seed_df[keep_cols], combined[keep_cols]], ignore_index=True)
    expanded['text_norm'] = expanded['text'].str.lower().str.replace(r'\s+', ' ', regex=True)
    expanded = expanded.drop_duplicates(subset=['filename', 'page_number', 'text_norm', 'clause_label']).drop(columns=['text_norm'])
    expanded = add_label_views(expanded, ROOT)
    expanded = apply_field_flags(expanded)
    expanded = expanded.sort_values(['filename', 'page_number', 'clause_label']).reset_index(drop=True)

    expanded.to_csv(PROC_DIR / 'labeled_chunks_expanded.csv', index=False)

    benchmark_rows = []
    qid = 1
    for (filename, clause_label), group in expanded.groupby(['filename', 'clause_label']):
        templates = QUESTION_TEMPLATES.get(clause_label, [])
        if not templates:
            continue
        top_rows = group.sort_values(['page_number', 'chunk_id']).head(2)
        for _, row in top_rows.iterrows():
            for template in templates:
                benchmark_rows.append({'qid': f'q{qid:03d}','filename': filename,'question': template,'expected_clause': clause_label,'risk_weight': RISK_WEIGHTS.get(clause_label, 1),'evidence_chunk_id': row['chunk_id'],'evidence_page_number': row['page_number'],'evidence_section_title': row['section_title'],'route_label': row['route_label']})
                qid += 1
    benchmark = pd.DataFrame(benchmark_rows).drop_duplicates(subset=['filename', 'question', 'expected_clause', 'evidence_chunk_id']).reset_index(drop=True)
    benchmark.to_csv(PROC_DIR / 'query_benchmark_expanded.csv', index=False)

    pair_rows = []
    for _, qrow in benchmark.iterrows():
        doc_df = expanded[expanded['filename'] == qrow['filename']].copy()
        positives = doc_df[doc_df['clause_label'] == qrow['expected_clause']].head(2)
        negatives_same_doc = doc_df[doc_df['clause_label'] != qrow['expected_clause']].head(3)
        for _, prow in positives.iterrows():
            pair_rows.append({'qid': qrow['qid'],'query': qrow['question'],'filename': qrow['filename'],'chunk_id': prow['chunk_id'],'text': prow['text'],'label': 1,'expected_clause': qrow['expected_clause']})
        for _, nrow in negatives_same_doc.iterrows():
            pair_rows.append({'qid': qrow['qid'],'query': qrow['question'],'filename': qrow['filename'],'chunk_id': nrow['chunk_id'],'text': nrow['text'],'label': 0,'expected_clause': qrow['expected_clause']})
    reranker_pairs = pd.DataFrame(pair_rows)
    reranker_pairs.to_csv(PROC_DIR / 'reranker_pairs.csv', index=False)

    summary = {
        'source_documents_total': int(len(document_paths)),
        'source_documents_by_suffix': pd.Series([p.suffix.lower() for p in document_paths]).value_counts().to_dict() if document_paths else {},
        'expanded_labeled_rows': int(len(expanded)),
        'benchmark_questions': int(len(benchmark)),
        'reranker_pairs': int(len(reranker_pairs)),
        'manual_seed_rows': int(len(seed_df)),
        'manual_seed_documents': int(seed_df['filename'].nunique()),
        'weak_label_documents': int(expanded['filename'].nunique()),
        'label_distribution': expanded['clause_label'].value_counts().to_dict(),
        'note': 'Full repo corpus path. Includes tender PDFs plus archived official HTML documents. Helper README files are excluded from training.'
    }
    (PROC_DIR / 'supervised_asset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    build_assets()
