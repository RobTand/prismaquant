# Census checkpoint JSON streaming

Scoped completion of #2079, parent #1301.

Use `digests.checkpoint_json_sha256` for the checkpoint digest. The
`DIRECT_UTF8_STRICT` codec emits sorted compact JSON. The encoder streams the
first two levels of dictionaries and lists. It passes deeper values to the
direct encoder. The existing `_stream_sha256` loop consumes the UTF-8 chunks
in order. Changing chunk boundaries must preserve the byte stream.
The inherited depth and error order are deliberate. A shallow non-string key
raises the reader's own error, while deeper numeric-key leaves retain their
direct-encoder acceptance. Mixed-key sorting, unsupported values, cycles,
nonfinite numbers and UTF-8 surrogate errors retain their original exception
type, text and cause. An earlier nonfinite leaf still fails before a later bad
key; a whole-graph precheck would change that behavior. The chunk partition
also preserves the Unicode error's leaf-relative offset and avoids one large
whole-roster JSON allocation.

Actual old production outcomes were captured through PB action
`e7a5fcbf70f9f15704a2c56cdc909c6081afc9598f00df67ed2fe83375869726`, source
snapshot `48b696a72ce991c702a5a20d3040a789b924897c`, before replacement source
was sealed. Eighteen byte/error cases passed; one intended owner-routing seam
failed, no skips. The immutable old log supplies all 18 fixture rows; no
replacement-code output was recorded into the goldens. Existing corpus/source
identity and selected-cache tests provide integration coverage.

This branch removes exactly two primitive scopes, 508 to 506, with no new
allowance. Other pending #1301 slices remove different scopes; each actual
combined baseline must be checked after integration. No CPU/GPU speedup,
memory reduction, original-model or serving qualification is claimed.
