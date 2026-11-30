"""The live strict-JSON hooks refuse duplicate members with their own errors."""

from __future__ import annotations

import json

import pytest

from prismaquant import container_runtime_identity as IDENTITY
from tools import prismaquant_runtime_snapshot as SNAPSHOT
from tools import serve_fingerprint as FINGERPRINT

DUP = '{"a": 1, "b": 2, "a": 3}'
OK = '{"a": 1, "b": 2}'


def test_pin_hook_refuses_duplicates():
    with pytest.raises(ValueError, match=r"serving pin repeats JSON key 'a'"):
        json.loads(DUP, object_pairs_hook=FINGERPRINT._reject_duplicate_pin_keys)
    assert json.loads(OK, object_pairs_hook=FINGERPRINT._reject_duplicate_pin_keys) == {"a": 1, "b": 2}


def test_models_hook_refuses_duplicates():
    with pytest.raises(ValueError, match=r"models response repeats JSON key 'a'"):
        json.loads(DUP, object_pairs_hook=FINGERPRINT._reject_duplicate_json_keys)


def test_snapshot_hook_refuses_duplicates():
    with pytest.raises(SNAPSHOT.SnapshotError, match=r"duplicate manifest member 'a'"):
        json.loads(DUP, object_pairs_hook=SNAPSHOT._reject_duplicate_members)


def test_identity_hook_refuses_duplicates():
    with pytest.raises(IDENTITY.RuntimeIdentityError, match=r"duplicate JSON member 'a'"):
        json.loads(DUP, object_pairs_hook=IDENTITY._reject_duplicate_members)
