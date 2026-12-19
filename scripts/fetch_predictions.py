"""Download the saved predictions used in the paper into results/.

    pip install huggingface_hub
    python scripts/fetch_predictions.py
    python scripts/07_analysis.py   # needs data/ too: run stages 01-02 first
"""
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "youkijiudai/financial-ner-domain-shift"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    local = Path(snapshot_download(REPO_ID, repo_type="dataset",
                                   allow_patterns=["predictions/*"]))
    RESULTS.mkdir(exist_ok=True)
    for p in sorted((local / "predictions").iterdir()):
        shutil.copy(p, RESULTS / p.name)
        print("->", RESULTS / p.name)


if __name__ == "__main__":
    main()
