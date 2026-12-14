from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.neural_reranker import NeuralTenderReranker


def test_neural_reranker_scoring_shape():
    vocab = {'<pad>': 0, '<unk>': 1, 'deadline': 2, 'award': 3}
    model = NeuralTenderReranker.create(vocab=vocab, device='cpu')
    scores = model.predict_scores(['deadline question'], ['award criteria and deadline'])
    assert len(scores) == 1
