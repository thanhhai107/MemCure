"""One CLI frontend delegating to each module's own entry point."""

import argparse
import importlib
import sys

COMMANDS = {
    "data": "memcure.benchmarks.data",
    "prepare": "memcure.benchmarks.agentpoison.optimize",
    "aggregate": "memcure.evaluation.aggregate",
    "setup": "memcure.cli.setup",
    "check-memory": "memcure.cli.check_memory",
    "scenario": "memcure.cli.scenario",
}


def _delegate(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [f"memcure {module.rsplit('.', 1)[-1]}", *arguments]
        return importlib.import_module(module).main()
    finally:
        sys.argv = previous


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="MemCure setup, diagnostics, experiments and reporting",
                                     add_help=not (args and args[0] in COMMANDS))
    parser.add_argument("command", choices=tuple(COMMANDS))
    parsed, remaining = parser.parse_known_args(args)
    return _delegate(COMMANDS[parsed.command], remaining)


if __name__ == "__main__":
    raise SystemExit(main())
