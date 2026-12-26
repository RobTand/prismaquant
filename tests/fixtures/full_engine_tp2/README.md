# TP2 report fixtures

The producer assembled these two reports from synthetic CPU inputs.
They give no GPU, placement, runtime qualification or price evidence.
The absolute paths identify the original sandbox.
The fixtures use PQX schema names. The report hashes below cover the updated files.

- Producer commit `e3f75d880097832b02d6eb586517e472b34a7963`
- Generator `tests/fixtures/generate_full_engine_tp2_protocol.py --output tp2-protocol`
- PrismaBuild action `a5b56cd19c708a12f55cc79344fb94db74d82cbf371c7403f251e335151fbdf4`
- Resources were 2 CPUs, 2 GiB and 1 native thread.
- `report-rank0.json` SHA-256 `9ba587cc77e6693622d0a8ec015159c29c3345b8c75d1fd3c8bd50523ffbdd84`
- `report-rank1.json` SHA-256 `60a51432c4280fe013b76ee1e6a804f6c85a87b383d3462b5b347aaba1af1503`

The reader must refuse missing ownership, observer or fixed-resource evidence.
The v3 off-step peak gives an observation only. It cannot bound a candidate placement.
