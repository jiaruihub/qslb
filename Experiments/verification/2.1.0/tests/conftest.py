import sys
from pathlib import Path
for parent in Path(__file__).resolve().parents:
    if (parent/'banditbench').is_dir():
        sys.path.insert(0,str(parent))
        sys.path.insert(0,str(parent.parent))
        break
