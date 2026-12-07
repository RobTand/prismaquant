"""Strict JSON and refusal vocabulary, independent of numerical artifact schemas."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import re
from typing import Any, NoReturn


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def unique_json_object(
    duplicate: Callable[[str], BaseException],
) -> Callable[[list[tuple[str, Any]]], dict[str, Any]]:
    """An ``object_pairs_hook`` that refuses a repeated key.

    ``json`` keeps the last of two equal keys, so one document would have two
    readings. The hook raises ``duplicate(key)``, the caller's own exception.
    """

    def object_from_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            seen = set()
            for key, _ in pairs:
                if key in seen:
                    raise duplicate(key)
                seen.add(key)
        return result

    return object_from_pairs


def strict_json_loads(
    text: str | bytes,
    *,
    duplicate: Callable[[str], BaseException],
    constant: Callable[[str], BaseException] | None = None,
) -> Any:
    """``json.loads`` that refuses a repeated key and, given ``constant``, NaN.

    ``duplicate(key)`` and ``constant(name)`` build the caller's exceptions;
    ``name`` is ``NaN``, ``Infinity`` or ``-Infinity``. Without ``constant``
    those three parse as floats, as ``json.loads`` parses them. ``text`` is
    ``str`` or ``bytes``, as for ``json.loads``. A malformed document raises
    ``json.JSONDecodeError`` (a ``ValueError``) and undecodable bytes raise
    ``UnicodeDecodeError``; the caller wraps both in its own refusal.
    """
    if isinstance(text, (bytes, str)):
        import os

        if os.environ.get("PQ_CATALOG_RS") is not None:
            from .catalog_rs import (
                DuplicateJsonKeyError,
                NonFiniteJsonError,
                rs_strict_json_validate_and_hash,
            )

            raw = text if isinstance(text, bytes) else text.encode("utf-8")
            try:
                validated = rs_strict_json_validate_and_hash(
                    raw, reject_constants=constant is not None,
                )
            except DuplicateJsonKeyError as exc:
                raise duplicate(exc.key) from None
            except NonFiniteJsonError as exc:
                if constant is not None:
                    raise constant(exc.constant) from None
            except ValueError:
                validated = None
            if validated is not None:
                return json.loads(text)

    if constant is None:
        return json.loads(text, object_pairs_hook=unique_json_object(duplicate))

    def reject_constant(name: str) -> NoReturn:
        raise constant(name)

    return json.loads(text, object_pairs_hook=unique_json_object(duplicate),
                      parse_constant=reject_constant)


_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ASCII_CONTROL = re.compile(r"[\x00-\x1f]")
# Bazel canonical repository names use +, including rules_python++python+pq.
_PATH_COMPONENT = re.compile(r"[A-Za-z0-9._+-]+\Z")


class Contract:
    """One module's refusal vocabulary: the exception it raises and its prefix.

    ``fail`` and ``require`` carry any message. The typed checks speak the
    ``"{where} must be ..."`` vocabulary that the cluster-campaign and
    quality-prefill contracts share word for word, so a module that binds
    them refuses exactly as its own copies did.
    """

    __slots__ = ("error", "prefix")

    def __init__(self, error: type[BaseException] = ValueError, prefix: str = "") -> None:
        self.error = error
        self.prefix = prefix

    def exception(self, message: str) -> BaseException:
        """The refusal ``fail`` raises, for a caller that raises it itself."""
        return self.error(f"{self.prefix}{message}")

    def fail(self, message: str) -> NoReturn:
        raise self.exception(message)

    def require(self, condition: object, message: str) -> None:
        if not condition:
            raise self.exception(message)

    def mapping(self, value: object, *, where: str) -> Mapping[str, object]:
        if not isinstance(value, Mapping):
            self.fail(f"{where} must be an object")
        return value

    def exact_mapping(
        self, value: object, *, keys: frozenset[str], where: str,
    ) -> Mapping[str, object]:
        """An object whose keys are strings and exactly ``keys``."""
        self.mapping(value, where=where)
        if any(type(key) is not str for key in value):
            self.fail(f"{where} keys must be strings")
        actual, expected = set(value), set(keys)
        if actual != expected:
            self.fail(f"{where} fields differ: missing={sorted(expected - actual)}, "
                      f"extra={sorted(actual - expected)}")
        return value

    def integer(
        self, value: object, *, where: str, minimum: int, maximum: int = 2**63 - 1,
    ) -> int:
        """``type(value) is int``: a ``bool`` never satisfies an integer field."""
        if type(value) is not int or not minimum <= value <= maximum:
            self.fail(f"{where} must be an integer in [{minimum}, {maximum}]")
        return value

    def string(
        self, value: object, *, where: str, pattern: re.Pattern[str] | None = None,
    ) -> str:
        """A non-empty string with no padding or control characters."""
        if type(value) is not str or not value:
            self.fail(f"{where} must be a non-empty string")
        if value != value.strip() or _ASCII_CONTROL.search(value):
            self.fail(f"{where} contains whitespace padding or control characters")
        if pattern is not None and pattern.fullmatch(value) is None:
            self.fail(f"{where} has an invalid value")
        return value

    def sha256(self, value: object, *, where: str) -> str:
        """A lowercase hex SHA-256 digest."""
        return self.string(value, where=where, pattern=_SHA256_HEX)

    def absolute_posix_path(self, value: object, *, where: str) -> str:
        """A non-root absolute POSIX path of plain, traversal-free components."""
        raw = self.string(value, where=where)
        if not raw.startswith("/") or raw == "/":
            self.fail(f"{where} must be a non-root absolute POSIX path")
        components = raw.split("/")[1:]
        if any(component in {".", ".."} or _PATH_COMPONENT.fullmatch(component) is None
               for component in components):
            self.fail(f"{where} must be normalized and traversal-free")
        return raw


def exact_json_equals(a: object, b: object) -> bool:
    """Recursive JSON equality preserving exact scalar types (rejects bool/float vs int)."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return False
        for key, value in a.items():
            if type(key) is not str or key not in b:
                return False
            if not exact_json_equals(value, b[key]):
                return False
        return all(type(key) is str for key in b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(exact_json_equals(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def checkpoint_index_json(raw):
    return strict_json_loads(raw, duplicate=lambda key: ValueError(f"Checkpoint index repeats key {key!r}"))
