import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Satisfy settings.validate() without touching the real environment file.
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-0123456789")
