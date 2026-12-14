from __future__ import annotations
from pathlib import Path
import sys
import tempfile
import json
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.pipeline import RFPPipeline
from src.ingestion.document_loader import collect_document_paths

pipeline = RFPPipeline(PROJECT_ROOT / 'configs' / 'settings.yaml')

st.set_page_config(page_title='TenderBench Thesis Demo', layout='wide')
st.title('TenderBench Thesis Demo')
st.caption('Risk-aware procurement intelligence with neural reranking, adaptive routing, abstention, and contradiction review')

if 'state' not in st.session_state:
    st.session_state.state = None
if 'qa' not in st.session_state:
    st.session_state.qa = None

with st.sidebar:
    st.header('Corpus source')
    corpus_mode = st.radio(
        'Bundled corpus mode',
        ['Bundled repo corpus', 'Bundled demo tender PDFs', 'Upload your own documents'],
        index=0
    )
    show_manifest = st.checkbox('Show real-world procurement manifest summary', value=True)
    uploaded = st.file_uploader(
        'Upload one or more tender documents',
        type=['pdf', 'txt', 'md', 'html', 'htm'],
        accept_multiple_files=True
    )
    st.divider()
    st.header('Thesis-grade additions')
    st.markdown(
        """- TenderBench benchmark pack
- Neural procurement reranker
- Contradiction detector
- Abstention-aware answering
- Retrieval and discovery lab"""
    )
document_paths = []
if corpus_mode == 'Upload your own documents' and uploaded:
    for item in uploaded:
        suffix = Path(item.name).suffix or '.txt'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(item.getbuffer())
            document_paths.append(Path(tmp.name))
elif corpus_mode == 'Bundled demo tender PDFs':
    document_paths = sorted((PROJECT_ROOT / 'data' / 'raw' / 'tenders').glob('*.pdf'))
else:
    document_paths = collect_document_paths(
        PROJECT_ROOT / 'data' / 'raw' / 'tenders',
        PROJECT_ROOT / 'data' / 'raw' / 'official_corpus' / 'documents'
    )

st.sidebar.caption(f"Selected documents found: {len(document_paths)}")

load_clicked = st.sidebar.button('Load selected corpus', type='primary')
clear_clicked = st.sidebar.button('Clear loaded corpus')

if clear_clicked:
    st.session_state.state = None
    st.session_state.qa = None

if load_clicked:
    if not document_paths:
        st.warning('No documents found for the selected corpus mode.')
    else:
        with st.spinner(f'Loading {len(document_paths)} documents and building retrieval state...'):
            st.session_state.state = pipeline.process_documents(document_paths)
        st.session_state.qa = None

state = st.session_state.state
if state:
    stats = state['stats']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Documents', stats.document_count)
    c2.metric('Pages', stats.total_pages)
    c3.metric('Chunks', stats.total_chunks)
    c4.metric('Extraction completeness', state['extraction'].completeness_score)

    manifest_path = PROJECT_ROOT / 'data' / 'raw' / 'manifests' / 'real_world_procurement_manifest.csv'
    if manifest_path.exists():
        manifest_rows = len(pd.read_csv(manifest_path))
        st.caption(f'Live corpus docs: {stats.document_count} | Real-world manifest rows: {manifest_rows}')

    tabs = st.tabs([
        'Document Explorer',
        'Retrieval Lab',
        'Answering',
        'Extraction',
        'Risk Review',
        'Benchmark & Discovery',
        'Ablations & Calibration',
        'Dataset Card',
        'Real-world Corpus',
        'Runbook & Export'
    ])

    example_questions = [
        'What is the tender submission deadline?',
        'What are the award criteria?',
        'How should the tender be submitted?',
        'What are the conditions of participation?',
        'What is the estimated contract value?'
    ]

    with tabs[0]:
        page_df = pd.DataFrame([p.model_dump() for p in state['pages']])
        doc_summary = page_df.groupby('filename').agg(pages=('page_number', 'count')).reset_index()
        st.dataframe(doc_summary, use_container_width=True)
        st.caption(f"Embedding backend: {state['retriever'].embedding_backend_kind}")
        st.caption(f"Embedding device: {state['retriever'].embedding_device}")

        rows = []
        for chunk in state['chunks']:
            rows.append({
                'chunk_id': chunk.chunk_id,
                'filename': chunk.filename,
                'page': chunk.page_number,
                'predicted_clause': chunk.metadata.get('predicted_clause', 'unlabeled'),
                'predicted_route': chunk.metadata.get('predicted_route', 'unknown'),
                'trained_reranker_kind': chunk.metadata.get('trained_reranker_kind', ''),
                'preview': chunk.text[:220],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tabs[1]:
        question = st.selectbox('Question for retrieval comparison', example_questions, key='retrieval_q')
        static_hits = state['retriever'].retrieve(
            question, top_k_keyword=8, top_k_vector=8, top_k_final=6, use_reranking=False
        )
        reranked_hits = state['retriever'].retrieve(
            question, top_k_keyword=8, top_k_vector=8, top_k_final=6, use_reranking=True
        )

        left, right = st.columns(2)
        with left:
            st.subheader('Before reranking')
            st.dataframe(pd.DataFrame([
                {
                    'chunk_id': h.chunk.chunk_id,
                    'page': h.chunk.page_number,
                    'clause': h.chunk.metadata.get('predicted_clause'),
                    'score': round(h.combined_score, 4),
                    'preview': h.chunk.text[:180],
                }
                for h in static_hits
            ]), use_container_width=True)

        with right:
            st.subheader('After reranking')
            st.dataframe(pd.DataFrame([
                {
                    'chunk_id': h.chunk.chunk_id,
                    'page': h.chunk.page_number,
                    'clause': h.chunk.metadata.get('predicted_clause'),
                    'score': round(h.combined_score, 4),
                    'reranker_score': round(h.chunk.metadata.get('trained_reranker_score', 0.0), 4),
                    'preview': h.chunk.text[:180],
                }
                for h in reranked_hits
            ]), use_container_width=True)

    with tabs[2]:
        question = st.selectbox('Choose a demo question', example_questions, key='answer_q')
        custom_q = st.text_input('Or ask your own question')
        final_q = custom_q.strip() or question
        mode = st.radio('Serving policy', ['adaptive', 'static'], horizontal=True)

        if st.button('Run QA', type='primary'):
            st.session_state.qa = pipeline.answer_question(
                state['retriever'],
                final_q,
                adaptive=(mode == 'adaptive')
            )

        if st.session_state.qa:
            qa = st.session_state.qa
            st.write(qa.answer)

            meta1, meta2, meta3, meta4 = st.columns(4)
            meta1.metric('Confidence', qa.confidence)
            meta2.metric('Answer type', qa.answer_type)
            meta3.metric('Route', qa.route_name or 'n/a')
            meta4.metric('Evidence score', qa.evidence_score or 0)

            st.caption(f'Risk weight: {qa.risk_weight} | Compute units: {qa.estimated_compute_units or 0}')

            if qa.abstain_reason:
                st.warning(qa.abstain_reason)

            for flag in qa.contradiction_flags:
                st.error(flag)

            for ev, cite in zip(qa.evidence, qa.citations):
                st.markdown(f'- {ev}')
                st.caption(f'{cite.filename} | page {cite.page} | {cite.chunk_id}')

    with tabs[3]:
        extraction = state['extraction']
        req_df = pd.DataFrame([{'field': k, 'value': v} for k, v in extraction.fields.items()])
        st.dataframe(req_df, use_container_width=True)

    with tabs[4]:
        for risk in state['risks']:
            if risk.severity == 'high':
                st.error(f'{risk.category}: {risk.message}')
            elif risk.severity == 'medium':
                st.warning(f'{risk.category}: {risk.message}')
            else:
                st.info(f'{risk.category}: {risk.message}')

        if state.get('contradictions'):
            st.subheader('Contradiction candidates')
            st.dataframe(pd.DataFrame(state['contradictions']), use_container_width=True)

    with tabs[5]:
        results_dir = PROJECT_ROOT / 'results'
        for fname in [
            'thesis_evaluation_summary.json',
            'neural_reranker_metrics.json',
            'transformer_reranker_metrics.json',
            'thesis_failure_examples.csv',
            'thesis_benchmark_results.csv',
        ]:
            p = results_dir / fname
            if p.exists():
                st.markdown(f'**{fname}**')
                if p.suffix == '.csv':
                    st.dataframe(pd.read_csv(p), use_container_width=True)
                else:
                    st.json(json.loads(p.read_text(encoding='utf-8')))

        fig_dir = results_dir / 'figures'
        for fig_name in [
            'thesis_retrieval_comparison.png',
            'thesis_route_distribution.png',
            'thesis_evidence_score_hist.png',
            'retrieval_by_clause.png',
        ]:
            fig_path = fig_dir / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=fig_name)

    with tabs[6]:
        results_dir = PROJECT_ROOT / 'results'
        for fname in ['ablation_summary.csv', 'calibration_table.csv']:
            p = results_dir / fname
            if p.exists():
                st.markdown(f'**{fname}**')
                st.dataframe(pd.read_csv(p), use_container_width=True)

        fig_dir = results_dir / 'figures'
        for fig_name in ['ablation_summary.png', 'evidence_score_calibration.png']:
            fig_path = fig_dir / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=fig_name)

    with tabs[7]:
        card = PROJECT_ROOT / 'docs' / 'dataset_card.md'
        if card.exists():
            st.markdown(card.read_text(encoding='utf-8'))

        summary = PROJECT_ROOT / 'data' / 'annotations' / 'dataset_summary.json'
        if summary.exists():
            st.json(json.loads(summary.read_text(encoding='utf-8')))

    with tabs[8]:
        manifest_path = PROJECT_ROOT / 'data' / 'raw' / 'manifests' / 'real_world_procurement_manifest.csv'
        if manifest_path.exists():
            manifest_df = pd.read_csv(manifest_path)
            st.dataframe(manifest_df, use_container_width=True)
            if show_manifest:
                st.caption(f'Real-world manifest rows: {len(manifest_df)} | sources: {manifest_df.source_portal.nunique()}')

    with tabs[9]:
        st.code(
            """python scripts/prepare_realworld_seed_corpus.py
python scripts/build_supervised_assets.py
python scripts/build_tenderbench_dataset.py
python scripts/train_route_and_field_models.py
python scripts/train_reranker.py
python scripts/train_neural_reranker.py
python scripts/train_transformer_reranker.py
python scripts/run_external_baselines.py
python scripts/run_trust_evaluation.py
python scripts/run_thesis_evaluation.py
streamlit run app/streamlit_app.py
uvicorn app.api:app --host 0.0.0.0 --port 8000""",
            language="bash",
        )

        if st.button('Export analysis package'):
            paths = pipeline.export(
                qa_response=st.session_state.qa,
                extraction=state['extraction'],
                risks=state['risks'],
                corpus_summary=state['stats'].model_dump(),
            )
            st.success('Exported artefacts.')
            st.json({k: str(v) for k, v in paths.items()})

else:
    st.info('Choose a bundled corpus mode, then click "Load selected corpus".')