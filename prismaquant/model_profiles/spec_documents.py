"""Read the model structure documents shipped with the profiles."""
from pathlib import Path

_SPEC_DIR = Path(__file__).resolve().parent / "specs"


def read_structure_document(profile_name: str) -> str | None:
    try:
        return (_SPEC_DIR / f"{profile_name}.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def structure_spec_ids() -> tuple[str, ...]:
    return tuple(sorted(path.name.removesuffix(".json") for path in _SPEC_DIR.iterdir()
                        if path.name.endswith(".json") and not path.name.startswith("_")))
