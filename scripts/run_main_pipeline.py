from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the phase-only holography baseline.")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "src"))

    from holo_trial.config import load_config
    from holo_trial.pipeline import run_pipeline

    config = load_config(args.config)
    outputs = run_pipeline(config=config, repo_root=repo_root)
    print(f"Pipeline completed successfully in {outputs.runtime_seconds:.2f} seconds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
