"""Hugging Face Spaces entrypoint.

This file is intentionally placed at repository root because Spaces expects
an `app.py` entrypoint by default.
"""

import os
import sys


def _add_project_to_path():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    just_dance_dir = os.path.join(repo_root, "projects", "just_dance")
    if just_dance_dir not in sys.path:
        sys.path.insert(0, just_dance_dir)


def main():
    _add_project_to_path()
    # Import after sys.path update
    from projects.just_dance.app import create_demo  # type: ignore

    demo = create_demo()
    # Spaces requirement: do not set share=True or server_name=0.0.0.0
    demo.launch()


if __name__ == "__main__":
    main()

