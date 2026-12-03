"""Campaign metadata keeps its inherited comparison and sampling byte recipes."""
import hashlib
import math

import pytest

from prismaquant.digests import DIRECT_ASCII_SPACED_LAX_DEFAULT_STR
from prismaquant.tessera_campaign_table import MergeRefused, _keystream, require_equal


def test_comparison_profile_keeps_spaces_unicode_nonfinite_and_fallback():
    class Label:
        def __str__(self):
            return 'héllo'

    value = {'z': float('nan'), 'a': Label(), 'n': {10: 1, 2: 3}}
    assert DIRECT_ASCII_SPACED_LAX_DEFAULT_STR.text(value) == (
        '{"a": "h\\u00e9llo", "n": {"2": 3, "10": 1}, "z": NaN}')
    assert require_equal('metadata', {'a': value, 'b': value}) is value
    with pytest.raises(MergeRefused, match=r'rows disagree on metadata: a=.*b='):
        require_equal('metadata', {'a': value, 'b': {'z': 0}})


@pytest.mark.parametrize("seed,label", [(42, "audit:stack"), (-17, "café😀")])
def test_sampling_stream_keeps_sha256_counter_word_order(seed, label):
    stream = _keystream(seed, label)
    for counter in range(3):
        expected = hashlib.sha256(f'{seed}:{label}:{counter}'.encode()).digest()
        for offset in range(0, 32, 8):
            assert next(stream) == int.from_bytes(expected[offset:offset + 8], 'big') / (1 << 64)


def test_sampling_stream_refuses_a_surrogate():
    with pytest.raises(UnicodeEncodeError) as error:
        next(_keystream(0, "\ud800"))
    assert (error.value.encoding, error.value.object, error.value.start) == ("utf-8", "0:\ud800:0", 2)
