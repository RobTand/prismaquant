"""Run the bounded EXL3 replay diagnostic."""
from experiments.exl3_replay_diagnostic import (
    EXL3, build_report, finish_replay_capture, install_replay, probe, producer_identity,
    remove_replay, replay_request,
)


def parse_args(argv=None):
    from experiments.exl3_replay_cli import parse_args as parse
    return parse(argv)


def main(argv=None):
    from experiments.exl3_replay_cli import main as run
    return run(argv)


if __name__ == "__main__":
    main()
