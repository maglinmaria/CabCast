"""Import-path bootstrap for direct Streamlit script execution."""
from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_root(script_file: str | Path) -> Path:
    """Make the repository root importable, deriving it from the script path."""
    project_root = Path(script_file).resolve().parents[2]
    root_text = str(project_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return project_root
