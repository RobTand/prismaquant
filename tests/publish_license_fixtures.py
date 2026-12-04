"""Test artifacts with the canonical publication license."""
import pathlib


def _license_card(model_dir):
    template = (pathlib.Path(__file__).resolve().parents[1] / "licenses"
                / "PRISMAQUANT-WEIGHTS-LICENSE-1.0.md").read_text()
    (model_dir / "LICENSE").write_text(template.replace("<repository>", "test-artifact"))
    tldr = template[template.index("> **TL;DR.**"):].split("\n\n", 1)[0]
    (model_dir / "README.md").write_text(
        "---\nlicense: other\nlicense_name: prismaquant-weights-license-1.0\n"
        "license_link: https://huggingface.co/rdtand/test-artifact/blob/main/LICENSE\n"
        f"---\n\n# Test artifact\n\n{tldr}\n"
    )
