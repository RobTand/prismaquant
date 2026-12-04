"""Locate the installed Tessera producer metadata."""
from importlib import resources


def contract_resource_path():
    """Locate installed producer metadata without importing its serving package.

    Resource traversal from the importable Tessera package supports source and
    wheel layouts while retaining the exact packaged contract bytes.
    """
    return resources.files("tessera").joinpath("serving", "runtime_contract.json")
