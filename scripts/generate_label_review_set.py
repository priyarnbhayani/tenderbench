from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "processed" / "labeled_chunks_seed.csv"
OUT = ROOT / "data" / "processed" / "label_review_template.csv"


def main():
    df = pd.read_csv(SEED).copy()
    df["review_status"] = "needs_review"
    df["reviewed_label"] = ""
    df["review_notes"] = ""
    df.to_csv(OUT, index=False)
    print(f"Saved review template -> {OUT}")


if __name__ == "__main__":
    main()
