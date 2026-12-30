from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from integrated_ica.evaluation import run_all

if __name__ == "__main__":
    payload = run_all(ROOT)
    print("Final evaluation complete.")
    print(payload["context"])
