from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import math
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.core.pipeline import RFPPipeline, synthesize_answer
from src.ingestion.document_loader import collect_document_paths

RESULTS_DIR = ROOT / 'results'
FIG_DIR = RESULTS_DIR / 'figures'


def collect_eval_docs(corpus_mode: str = 'full_repo', max_docs: int | None = None):
    if corpus_mode == 'pdf_only':
        docs = collect_document_paths(ROOT / 'data' / 'raw' / 'tenders')
    else:
        docs = collect_document_paths(
            ROOT / 'data' / 'raw' / 'tenders',
            ROOT / 'data' / 'raw' / 'official_corpus' / 'documents',
        )
    if max_docs is not None:
        docs = docs[: int(max_docs)]
    return docs


def build_benchmark_frame(size: int = 120, seed: int = 42, filenames=None) -> pd.DataFrame:
    qdf = pd.read_csv(ROOT / 'data' / 'annotations' / 'questions_gold.csv')
    if filenames is not None:
        qdf = qdf[qdf.filename.isin(filenames)]
    (ROOT / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
    qdf = qdf[qdf['answerability'] == 'answerable'].copy()
    qdf = qdf[qdf['evidence_chunk_id'].notna()].copy()
    qdf = qdf.drop_duplicates(subset=['qid']).reset_index(drop=True)

    groups = []
    total = len(qdf)
    clauses = qdf['expected_clause'].dropna().unique().tolist()
    min_per_clause = max(6, size // max(len(clauses), 1) // 2)
    taken_ids = set()
    for clause, grp in qdf.groupby('expected_clause'):
        target = max(min_per_clause, int(round(size * len(grp) / max(total, 1))))
        target = min(target, len(grp))
        part = grp.sample(n=target, random_state=seed)
        groups.append(part)
        taken_ids.update(part['qid'].tolist())

    bench = pd.concat(groups, ignore_index=True).drop_duplicates(subset=['qid']) if groups else qdf.head(0)
    if len(bench) < size:
        remaining = qdf[~qdf['qid'].isin(taken_ids)]
        if not remaining.empty:
            extra_n = min(size - len(bench), len(remaining))
            bench = pd.concat([bench, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True)

    if len(bench) > size:
        keep = []
        rng_seed = seed
        for clause, grp in bench.groupby('expected_clause'):
            keep_n = min(len(grp), max(min_per_clause, int(round(size * len(grp) / len(bench)))))
            keep.append(grp.sample(n=keep_n, random_state=rng_seed))
            rng_seed += 1
        bench = pd.concat(keep, ignore_index=True).drop_duplicates(subset=['qid'])
        if len(bench) > size:
            bench = bench.sample(n=size, random_state=seed).reset_index(drop=True)

    bench = bench.sort_values(['expected_clause', 'risk_weight', 'filename', 'qid']).reset_index(drop=True)
    bench[['qid', 'filename', 'question', 'expected_clause', 'risk_weight', 'evidence_chunk_id', 'evidence_page_number', 'evidence_section_title', 'route_label']].to_csv(
        ROOT / 'data' / 'processed' / 'query_benchmark_presentation.csv', index=False
    )
    return bench[['qid', 'filename', 'question', 'expected_clause', 'risk_weight', 'evidence_chunk_id', 'evidence_page_number', 'evidence_section_title', 'route_label']]


def build_relevance_lookup() -> dict[str, dict[str, float]]:
    pairs = pd.read_csv(ROOT / 'data' / 'annotations' / 'relevance_pairs.csv')
    pairs = pairs[pairs['label'] > 0].copy()
    lookup: dict[str, dict[str, float]] = {}
    for row in pairs.itertuples():
        lookup.setdefault(row.qid, {})[row.chunk_id] = float(getattr(row, 'relevance_grade', 1.0))
    return lookup


def dcg_at_k(grades: list[float], k: int = 5) -> float:
    total = 0.0
    for idx, rel in enumerate(grades[:k], start=1):
        total += (2.0 ** rel - 1.0) / math.log2(idx + 1.0)
    return total


def metrics_for_hits(hits, relevant_grades: dict[str, float], target_id: str, k_values=(1, 3, 5)) -> dict[str, float]:
    relevant_grades = {target_id: 1.0, **relevant_grades}
    relevant_ids = set(relevant_grades)
    rows: dict[str, float] = {}
    for k in k_values:
        found = {h.chunk.chunk_id for h in hits[:k]} & relevant_ids
        rows[f'hit_at_{k}'] = float(bool(found))
        rows[f'target_hit_at_{k}'] = float(target_id in found)
        rows[f'recall_at_{k}'] = len(found) / len(relevant_ids)
    rr = 0.0
    for rank, h in enumerate(hits[:5], start=1):
        if h.chunk.chunk_id in relevant_ids:
            rr = 1.0 / rank
            break
    rows['mrr_at_5'] = rr
    grades = [relevant_grades.get(h.chunk.chunk_id, 0.0) for h in hits[:5]]
    ideal = sorted(relevant_grades.values(), reverse=True)
    denom = dcg_at_k(ideal, 5)
    rows['ndcg_at_5'] = float(dcg_at_k(grades, 5) / denom) if denom > 0 else 0.0
    return rows


def grounded_from_qa(qa, relevant_ids: set[str]) -> int:
    cited = {c.chunk_id for c in qa.citations}
    return int(bool(cited & relevant_ids))


def contradiction_usefulness_proxy(qa, grounded_hit: int) -> float | None:
    if not qa.contradiction_flags:
        return None
    return float((qa.answer_type == 'abstained') or (grounded_hit == 0))


def summarise_mode(df: pd.DataFrame, system_name: str) -> dict:
    contradiction_proxy = df['contradiction_flag_usefulness_proxy'].dropna()
    summary = {
        'system': system_name,
        'questions': int(len(df)),
        'hit_at_3': float(df.hit_at_3.mean()),
        'target_hit_at_3': float(df.target_hit_at_3.mean()),
        'recall_at_1': float(df['recall_at_1'].mean()),
        'recall_at_3': float(df['recall_at_3'].mean()),
        'recall_at_5': float(df['recall_at_5'].mean()),
        'risk_weighted_recall_at_3': float((df['recall_at_3'] * df['risk_weight']).sum() / max(df['risk_weight'].sum(), 1)),
        'mrr_at_5': float(df['mrr_at_5'].mean()),
        'ndcg_at_5': float(df['ndcg_at_5'].mean()),
        'grounded_answer_rate': float(df['grounded_answer_rate'].mean()),
        'abstention_rate': float(df['abstention_rate'].mean()),
        'risky_answer_rate': float(df['risky_answer_rate'].mean()),
        'contradiction_flag_usefulness_proxy': float(contradiction_proxy.mean()) if len(contradiction_proxy) else np.nan,
        'avg_latency_ms': float(df['latency_ms'].mean()),
        'avg_compute_units': float(df['compute_units'].mean()),
    }
    return summary


def evaluate(benchmark_size: int = 120, corpus_mode: str = 'full_repo', max_docs: int | None = None, seed: int = 42):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pipeline = RFPPipeline(ROOT / 'configs' / 'settings.yaml')
    docs = collect_eval_docs(corpus_mode=corpus_mode, max_docs=max_docs)
    paths = {path.name: path for path in docs}
    if not docs or len(paths) != len(docs):
        raise ValueError('Provide documents with unique filenames.')
    benchmark = build_benchmark_frame(size=benchmark_size, seed=seed, filenames=paths.keys())
    if benchmark.empty:
        raise ValueError('No matching answerable questions.')
    indexes = {}
    relevance_lookup = build_relevance_lookup()

    mode_rows = {m: [] for m in ['bm25_only', 'hybrid', 'hybrid_reranker', 'adaptive_abstention']}

    for item in benchmark.itertuples():
        if item.filename not in indexes:
            state = pipeline.process_documents([paths[item.filename]])
            ids = {chunk.chunk_id for chunk in state['chunks']}
            if len(ids) != len(state['chunks']):
                raise ValueError(f'Duplicate chunk identifiers in {item.filename}')
            indexes[item.filename] = state['retriever'], ids
        retriever, ids = indexes[item.filename]
        if item.evidence_chunk_id not in ids:
            raise ValueError(f'Missing reference chunk for {item.qid}')
        relevant_grades = {cid: grade for cid, grade in relevance_lookup.get(item.qid, {}).items() if cid in ids}
        relevant_grades.setdefault(item.evidence_chunk_id, 1.0)
        relevant_ids = set(relevant_grades)

        mode_specs = {
            'bm25_only': {'top_k_keyword': 10, 'top_k_vector': 0, 'top_k_final': 6, 'use_reranking': False, 'compute_units': 1.0, 'route_name': 'bm25_only'},
            'hybrid': {'top_k_keyword': 8, 'top_k_vector': 8, 'top_k_final': 6, 'use_reranking': False, 'compute_units': 2.0, 'route_name': 'hybrid'},
            'hybrid_reranker': {'top_k_keyword': 8, 'top_k_vector': 8, 'top_k_final': 6, 'use_reranking': True, 'compute_units': 2.8, 'route_name': 'hybrid_reranker'},
        }

        for mode, spec in mode_specs.items():
            t0 = time.perf_counter()
            hits = retriever.retrieve(
                item.question,
                top_k_keyword=spec['top_k_keyword'],
                top_k_vector=spec['top_k_vector'],
                top_k_final=spec['top_k_final'],
                use_reranking=spec['use_reranking'],
            )
            qa = synthesize_answer(
                question=item.question,
                retrieved=hits,
                use_llm=False,
                route_meta={
                    'route_name': spec['route_name'],
                    'compute_units': spec['compute_units'],
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            hit_metrics = metrics_for_hits(hits, relevant_grades, item.evidence_chunk_id)
            grounded_hit = grounded_from_qa(qa, relevant_ids)
            mode_rows[mode].append({
                'qid': item.qid,
                'question': item.question,
                'expected_clause': item.expected_clause,
                'risk_weight': int(item.risk_weight),
                **hit_metrics,
                'grounded_answer_rate': grounded_hit,
                'abstention_rate': int(qa.answer_type == 'abstained'),
                'risky_answer_rate': int((qa.answer_type != 'abstained') and grounded_hit == 0),
                'contradiction_flag_usefulness_proxy': contradiction_usefulness_proxy(qa, grounded_hit),
                'latency_ms': latency_ms,
                'compute_units': spec['compute_units'],
                'answer_type': qa.answer_type,
                'contradiction_count': len(qa.contradiction_flags),
            })

        t1 = time.perf_counter()
        route, hits = pipeline.retrieve_for_question(retriever, item.question, adaptive=True)
        qa = synthesize_answer(
            question=item.question,
            retrieved=hits,
            use_llm=False,
            route_meta=route,
        )
        latency_ms = (time.perf_counter() - t1) * 1000.0
        hit_metrics = metrics_for_hits(hits, relevant_grades, item.evidence_chunk_id)
        grounded_hit = grounded_from_qa(qa, relevant_ids)
        mode_rows['adaptive_abstention'].append({
            'qid': item.qid,
            'question': item.question,
            'expected_clause': item.expected_clause,
            'risk_weight': int(item.risk_weight),
            **hit_metrics,
            'grounded_answer_rate': grounded_hit,
            'abstention_rate': int(qa.answer_type == 'abstained'),
            'risky_answer_rate': int((qa.answer_type != 'abstained') and grounded_hit == 0),
            'contradiction_flag_usefulness_proxy': contradiction_usefulness_proxy(qa, grounded_hit),
            'latency_ms': latency_ms,
            'compute_units': float(route.get('compute_units', 2.0)),
            'answer_type': qa.answer_type,
            'contradiction_count': len(qa.contradiction_flags),
            'adaptive_route': route['route_name'],
            'route_match': int(route['route_name'] == item.route_label),
        })

    detailed_frames = {}
    for mode, rows in mode_rows.items():
        df = pd.DataFrame(rows)
        detailed_frames[mode] = df
        df.to_csv(RESULTS_DIR / f'presentation_{mode}_detailed.csv', index=False)

    win_rows = [
        summarise_mode(detailed_frames['bm25_only'], 'BM25 only'),
        summarise_mode(detailed_frames['hybrid'], 'Hybrid retrieval'),
        summarise_mode(detailed_frames['hybrid_reranker'], 'Hybrid + reranker'),
        summarise_mode(detailed_frames['adaptive_abstention'], 'Hybrid + reranker + abstention'),
    ]
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(RESULTS_DIR / 'presentation_win_table.csv', index=False)

    # Backward-compatible summary files
    static_like = win_df[win_df['system'] == 'Hybrid retrieval'].iloc[0]
    reranked_like = win_df[win_df['system'] == 'Hybrid + reranker'].iloc[0]
    adaptive_like = win_df[win_df['system'] == 'Hybrid + reranker + abstention'].iloc[0]
    thesis_summary = {
        'benchmark_questions': len(benchmark),
        'corpus_mode': corpus_mode,
        'loaded_documents': len(indexes),
        'static_recall_at_3': float(static_like['recall_at_3']),
        'reranked_recall_at_3': float(reranked_like['recall_at_3']),
        'adaptive_recall_at_3': float(adaptive_like['recall_at_3']),
        'static_mrr_at_5': float(static_like['mrr_at_5']),
        'reranked_mrr_at_5': float(reranked_like['mrr_at_5']),
        'adaptive_mrr_at_5': float(adaptive_like['mrr_at_5']),
        'risk_weighted_static_recall_at_3': float(static_like['risk_weighted_recall_at_3']),
        'risk_weighted_reranked_recall_at_3': float(reranked_like['risk_weighted_recall_at_3']),
        'risk_weighted_adaptive_recall_at_3': float(adaptive_like['risk_weighted_recall_at_3']),
        'abstention_rate': float(adaptive_like['abstention_rate']),
        'grounded_answer_rate': float(adaptive_like['grounded_answer_rate']),
        'risky_answer_rate': float(adaptive_like['risky_answer_rate']),
        'contradiction_flag_usefulness_proxy': float(adaptive_like['contradiction_flag_usefulness_proxy']) if not pd.isna(adaptive_like['contradiction_flag_usefulness_proxy']) else None,
    }
    (RESULTS_DIR / 'thesis_evaluation_summary.json').write_text(json.dumps(thesis_summary, indent=2), encoding='utf-8')

    baseline_improved = pd.DataFrame([
        {'component': 'Recall@3', 'baseline': float(static_like['recall_at_3']), 'improved': float(reranked_like['recall_at_3']), 'adaptive': float(adaptive_like['recall_at_3'])},
        {'component': 'MRR@5', 'baseline': float(static_like['mrr_at_5']), 'improved': float(reranked_like['mrr_at_5']), 'adaptive': float(adaptive_like['mrr_at_5'])},
        {'component': 'Grounded answer rate', 'baseline': float(static_like['grounded_answer_rate']), 'improved': float(reranked_like['grounded_answer_rate']), 'adaptive': float(adaptive_like['grounded_answer_rate'])},
        {'component': 'Risky answer rate', 'baseline': float(static_like['risky_answer_rate']), 'improved': float(reranked_like['risky_answer_rate']), 'adaptive': float(adaptive_like['risky_answer_rate'])},
    ])
    baseline_improved.to_csv(RESULTS_DIR / 'baseline_vs_improved_table.csv', index=False)

    trust_eval = pd.DataFrame([
        {'metric': 'abstention_rate', 'value': float(adaptive_like['abstention_rate']), 'note': 'lower is better when recall remains strong'},
        {'metric': 'grounded_answer_rate', 'value': float(adaptive_like['grounded_answer_rate']), 'note': 'citation-grounded answer proxy'},
        {'metric': 'risky_answer_rate', 'value': float(adaptive_like['risky_answer_rate']), 'note': 'answered without grounded supporting citation'},
        {'metric': 'contradiction_flag_usefulness_proxy', 'value': float(adaptive_like['contradiction_flag_usefulness_proxy']) if not pd.isna(adaptive_like['contradiction_flag_usefulness_proxy']) else np.nan, 'note': 'flagged cases that ended in abstention or non-grounded output'},
        {'metric': 'manual_review_escalation_rate', 'value': float((detailed_frames['adaptive_abstention']['abstention_rate'] | (detailed_frames['adaptive_abstention']['contradiction_count'] > 0)).mean()), 'note': 'abstained or contradiction-flagged cases'},
    ])
    trust_eval.to_csv(RESULTS_DIR / 'trust_evaluation.csv', index=False)
    (RESULTS_DIR / 'trust_evaluation_summary.json').write_text(json.dumps({'status': 'presentation_ready', 'benchmark_questions': len(benchmark), 'metrics': trust_eval.to_dict(orient='records')}, indent=2), encoding='utf-8')

    static_adaptive = win_df[['system', 'recall_at_3', 'risk_weighted_recall_at_3', 'avg_latency_ms', 'avg_compute_units']].copy()
    static_adaptive.columns = ['mode', 'recall_at_3', 'risk_weighted_recall_at_3', 'average_latency_ms', 'average_compute_units']
    static_adaptive.to_csv(RESULTS_DIR / 'static_vs_adaptive_metrics.csv', index=False)
    static_adaptive[['mode', 'risk_weighted_recall_at_3']].to_csv(RESULTS_DIR / 'risk_weighted_comparison.csv', index=False)

    presentation_summary = {
        'benchmark_questions': len(benchmark),
        'loaded_documents': len(indexes),
        'corpus_mode': corpus_mode,
        'scope': 'within_document',
        'historical_corpus': {
            'trainable_documents': 79,
            'manual_seed_documents': 5,
            'weak_supervision_documents': 79,
            'note': 'expanded scale uses weak labels on top of the manual seed core; do not present this as 79 fully hand-labeled tenders',
        },
        'best_retrieval_mode': win_df.sort_values(['recall_at_3', 'grounded_answer_rate'], ascending=False).iloc[0]['system'],
        'best_safety_mode': win_df.sort_values(['risky_answer_rate', 'grounded_answer_rate'], ascending=[True, False]).iloc[0]['system'],
    }
    (RESULTS_DIR / 'presentation_summary.json').write_text(json.dumps(presentation_summary, indent=2), encoding='utf-8')

    failure_df = detailed_frames['adaptive_abstention'][(detailed_frames['adaptive_abstention']['grounded_answer_rate'] == 0) | (detailed_frames['adaptive_abstention']['abstention_rate'] == 1)].copy()
    failure_df.head(40).to_csv(RESULTS_DIR / 'thesis_failure_examples.csv', index=False)

    # Figures
    fig = plt.figure(figsize=(9, 4.5))
    ax = fig.add_subplot(111)
    plot_df = win_df.set_index('system')[['recall_at_3', 'mrr_at_5', 'grounded_answer_rate']]
    plot_df.plot(kind='bar', ax=ax, rot=15)
    ax.set_title('Presentation win table: retrieval and grounded answering')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'presentation_retrieval_comparison.png', dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(7.5, 5))
    ax = fig.add_subplot(111)
    for _, row in win_df.iterrows():
        ax.scatter(row['avg_compute_units'], row['avg_latency_ms'])
        ax.annotate(row['system'], (row['avg_compute_units'], row['avg_latency_ms']))
    ax.set_xlabel('Average compute units')
    ax.set_ylabel('Average latency (ms)')
    ax.set_title('Latency / compute trade-off for presentation modes')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'presentation_tradeoff.png', dpi=180)
    plt.close(fig)

    route_df = detailed_frames['adaptive_abstention'].groupby('adaptive_route').size().reset_index(name='count') if 'adaptive_route' in detailed_frames['adaptive_abstention'].columns else pd.DataFrame(columns=['adaptive_route','count'])
    if not route_df.empty:
        route_df.to_csv(RESULTS_DIR / 'adaptive_route_summary.csv', index=False)
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        route_df.plot(x='adaptive_route', y='count', kind='bar', ax=ax)
        ax.set_title('Adaptive route distribution')
        ax.set_ylabel('Questions')
        fig.tight_layout()
        fig.savefig(FIG_DIR / 'thesis_route_distribution.png', dpi=180)
        plt.close(fig)

    print(json.dumps(presentation_summary, indent=2))
    print(win_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-size', type=int, default=120)
    parser.add_argument('--corpus-mode', choices=['full_repo', 'pdf_only'], default='full_repo')
    parser.add_argument('--max-docs', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    evaluate(benchmark_size=args.benchmark_size, corpus_mode=args.corpus_mode, max_docs=args.max_docs, seed=args.seed)


if __name__ == '__main__':
    main()
