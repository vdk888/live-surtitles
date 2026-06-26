"""pytest configuration and shared fixtures.

The surtitles codebase doesn't have a package structure (server.py and
embeddings.py at root), so we add the project root to sys.path here. This
lets `import server` and `import embeddings` work from the tests/ folder.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
