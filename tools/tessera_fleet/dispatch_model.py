"""Plan the partitions and resource demands of a Tessera export."""
import argparse
from pathlib import Path
from tools.tessera_fleet import model_worker as model


def model_export_row(workspace, spec, command, *, index=None, host=None, source=None):
    gpu = command == 'encode'
    argv = ['/usr/bin/python3', 'worker.py', command]
    if index is not None:
        argv += ['--index', str(index)]
    if host is not None:
        argv += ['--host', host]
    return {'cwd': str(source or Path(workspace) / 'source'), 'argv': argv,
            'demand': {'cpu': spec['cpus'] if gpu else 1,
                       'mem_gb': spec['mem_gb'] if gpu else spec['assembly_mem_gb'],
                       **({'gpu': 1} if gpu else {})},
            'tags': sorted(set(spec['tags'] + ([host] if host else []))),
            'env': {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
            'retry_safe': True, 'timeout_s': 1800,
            'container_images': [spec['image']] if 'image' in spec else []}


def part_records(spec):
    records = []
    for index in range(spec['count']):
        record = model.read_json(Path(spec['parts']) / f'part-{index:05d}' / 'pb-result.json')
        if record.get('index') != index or record.get('contract') != spec['contract']:
            raise ValueError(f'part {index}: record belongs to another export')
        records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--source', type=Path, help='the complete Tessera source export to dispatch')
    parser.add_argument('--plan', type=Path, help='the layer plan the campaign partitions into quanta')
    parser.add_argument('--encoder-revision', help='full immutable commit ID of the encoder to pin')
    parser.add_argument('--image', help='qualified producer repository@sha256 digest')
    parser.add_argument('--out', type=Path, help='shared path the assembled model is written to')
    parser.add_argument('--workspace', type=Path, help='directory for the dispatch job, receipts and state')
    parser.add_argument('--cpus', type=int, default=1, help='CPU reservation for each layer quantum')
    parser.add_argument('--mem-gb', type=int, default=16, help='memory reservation for each layer quantum, in GB')
    parser.add_argument('--assembly-mem-gb', type=int, default=4, help='memory reservation for the assembly action, in GB')
    parser.add_argument('--tag', action='append', dest='tags', default=None, help='placement tag; repeatable, defaults to gb10')
    parser.add_argument('--dry-run', action='store_true',
                        help='derive source partitions and construction-census inputs; do not stage or submit')
    args = parser.parse_args(argv)
    if min(args.cpus, args.mem_gb, args.assembly_mem_gb) < 1:
        parser.error('resource reservations must be positive')
    if not args.dry_run or args.source is None or args.plan is None:
        parser.error('planning requires --dry-run, --source and --plan')
    from prismaquant import digests
    from prismaquant.tessera_export_lane import export_setup
    setup = export_setup(args.source, model.read_json(args.plan))
    spec = {'cpus': args.cpus, 'mem_gb': args.mem_gb,
            'assembly_mem_gb': args.assembly_mem_gb, 'tags': args.tags or ['gb10']}
    setup['encode_rows'] = [model_export_row(args.workspace or Path('<workspace>'), spec,
                                        'encode', index=part['index'])
                            for part in setup['partitions']]
    setup['execution_inputs'] = {'encoder_revision': args.encoder_revision,
                                 'image': args.image, 'out': str(args.out) if args.out else None}
    print(digests.INSERTION_ASCII_INDENT2_LAX.text(setup))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f'dispatch_model: {exc}')
