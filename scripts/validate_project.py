from pathlib import Path
import py_compile

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    ROOT / "app" / "streamlit_app.py",
    ROOT / "src" / "core" / "pipeline.py",
    ROOT / "src" / "retrieval" / "hybrid_retriever.py",
    ROOT / "src" / "retrieval" / "index_store.py",
    ROOT / "src" / "extraction" / "requirement_extractor.py",
    ROOT / "src" / "analysis" / "risk_engine.py",
]

def main():
    for f in FILES:
        py_compile.compile(str(f), doraise=True)
        print("OK:", f.relative_to(ROOT))
    print("\nProject validation passed.")

if __name__ == "__main__":
    main()
