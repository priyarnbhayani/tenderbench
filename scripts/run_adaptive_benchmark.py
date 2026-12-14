from pathlib import Path
import json
import pandas as pd
from src.core.pipeline import RFPPipeline
from src.evaluation.benchmark_runner import run_static_vs_adaptive_benchmark
from src.evaluation.risk_weighted_metrics import risk_weighted_recall

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = RFPPipeline(ROOT / "configs" / "settings.yaml")
PDFS = sorted((ROOT / "data" / "raw" / "tenders").glob("*.pdf"))
QUESTIONS = pd.read_csv(ROOT / "data" / "processed" / "query_benchmark.csv")
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    state = PIPELINE.process_documents(PDFS)
    bench = run_static_vs_adaptive_benchmark(state["retriever"], QUESTIONS, PIPELINE.router)
    bench.to_csv(RESULTS_DIR / "static_vs_adaptive_metrics.csv", index=False)

    summary = pd.DataFrame([
        {
            "system": "static",
            "retrieval_success_rate": bench["static_success"].mean(),
            "risk_weighted_recall": risk_weighted_recall(bench["static_success"], bench["risk_weight"]),
            "avg_latency_ms": bench["static_latency_ms"].mean(),
            "avg_compute_units": bench["static_compute_units"].mean(),
        },
        {
            "system": "adaptive",
            "retrieval_success_rate": bench["adaptive_success"].mean(),
            "risk_weighted_recall": risk_weighted_recall(bench["adaptive_success"], bench["risk_weight"]),
            "avg_latency_ms": bench["adaptive_latency_ms"].mean(),
            "avg_compute_units": bench["adaptive_compute_units"].mean(),
        },
    ])
    summary.to_csv(RESULTS_DIR / "risk_weighted_comparison.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
