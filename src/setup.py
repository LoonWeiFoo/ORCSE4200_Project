#Set-up file for ROOT DATA and FIG so you don't have to copy the whole chunk for each py

import sys
from pathlib import Path
import yaml

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
DATA = ROOT / CFG["paths"]["raw_shapefile"]
FIG = ROOT / CFG["paths"]["figures"]