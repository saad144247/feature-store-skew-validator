import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("FEATURE_STORE_DATA_DIR", "/tmp/feature_store_data")

from feature_store.service import app  # noqa: E402,F401