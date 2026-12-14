from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.pipeline import RFPPipeline


def test_pipeline_smoke():
    pipeline = RFPPipeline(ROOT / 'configs' / 'settings.yaml')
    pdfs = sorted((ROOT / 'data' / 'raw' / 'tenders').glob('*.pdf'))
    state = pipeline.process_documents(pdfs)
    assert state['stats'].document_count >= 1
    qa = pipeline.answer_question(state['retriever'], 'What are the award criteria?', adaptive=True)
    assert qa.answer
    assert qa.route_name in {'cheap', 'standard', 'expensive'}
