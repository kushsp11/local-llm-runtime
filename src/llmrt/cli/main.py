import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="llmrt")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version")
    args = parser.parse_args()

    if args.command == "version":
        from llmrt import __version__
        print(__version__)
