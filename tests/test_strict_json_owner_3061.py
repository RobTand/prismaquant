"""Three engine-reply readers parse strict JSON through ``contract_checks.strict_json_loads`` (PQ #3061).

Each reader refused a repeated key and a NaN or Infinity literal with its own
``object_pairs_hook``. The cases pin the text each reader's refusal carries, so
the move to the one owner changes no message. ``staged_manifest`` keeps its own
hook: importing ``contract_checks`` there grows the reach of eight host tests,
which the graph-impact ratchet refuses. Its refusal is pinned here all the same.
"""
from __future__ import annotations

import ast
import inspect
import math
from types import SimpleNamespace

import pytest

from prismaquant import (
    contract_checks,
    measured_prices_rs,
    resource_report_rs,
    staged_manifest,
    rate_surface,
)

READERS = (measured_prices_rs, resource_report_rs, rate_surface)


@pytest.mark.parametrize("module", READERS, ids=lambda m: m.__name__)
def test_the_reader_owns_no_json_hook_and_uses_the_shared_loader(module):
    hooks = [node.arg for node in ast.walk(ast.parse(inspect.getsource(module)))
             if isinstance(node, ast.keyword) and node.arg in ("object_pairs_hook", "parse_constant")]
    assert hooks == []
    assert module.strict_json_loads is contract_checks.strict_json_loads


@pytest.mark.parametrize("raw", [b'{"a": 1, "a": 2}', '{"a": {"b": 1, "b": 1}}'])
def test_the_staged_manifest_refuses_a_repeated_field(raw):
    with pytest.raises(staged_manifest.ManifestRefused, match=r"\Aduplicate document fields\Z"):
        staged_manifest.decode_document(raw)


def test_the_staged_manifest_still_reads_a_nan_literal_as_a_float():
    assert math.isnan(staged_manifest.decode_document(b'{"a": NaN}')["a"])


@pytest.mark.parametrize(("raw", "message"), [
    (b'{"a": 1, "a": 2}', "duplicate key"),
    (b'{"a": Infinity}', "Infinity"),
])
def test_the_resource_report_reply_refusal_text_is_kept(raw, message):
    with pytest.raises(RuntimeError, match=rf"read reply is not strict UTF-8 JSON: {message}\Z"):
        resource_report_rs._rr_reply("read", raw)


@pytest.mark.parametrize(("raw", "message"), [
    (b'{"a": 1, "a": 2}', "repeated JSON key"),
    (b'{"a": NaN}', "non-finite JSON constant NaN"),
])
def test_the_measured_prices_reply_refusal_text_is_kept(raw, message):
    done = SimpleNamespace(returncode=0, stdout=raw, stderr=b"")
    with pytest.raises(RuntimeError, match=rf"\Apq-measured-prices-rs returned malformed JSON: {message}\Z"):
        measured_prices_rs._reply(done)


def test_a_reply_is_decoded_as_utf8_text_so_a_byte_order_mark_is_refused():
    # json.loads on bytes would detect the BOM and decode it away.
    with pytest.raises((ValueError, RuntimeError)):
        resource_report_rs._rr_reply("read", b'\xef\xbb\xbf{"a": 1}')
