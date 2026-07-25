from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".npy", ".npz", ".mat", ".pkl", ".pth", ".pt", ".parquet"}


def test_release_tree_contains_no_data_cache_or_model_artifact():
    violations = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or ".venv" in path.parts:
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(str(path.relative_to(ROOT)))

    assert not violations, "licensed or derived artifacts found: " + ", ".join(violations)
