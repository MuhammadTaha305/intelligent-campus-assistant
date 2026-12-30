from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from integrated_ica.visualize import generate_all
if __name__=="__main__":
    generate_all(ROOT)
    print(f"Figures written to {ROOT/'figures'}")
