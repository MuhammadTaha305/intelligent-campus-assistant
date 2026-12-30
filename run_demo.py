from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from integrated_ica.cli import print_demo
from integrated_ica.core import IntegratedCampusAssistant

if __name__ == "__main__":
    print_demo(IntegratedCampusAssistant(ROOT))
