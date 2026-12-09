import argparse
import json

from .generate import answer
from .ingest import ingest


def main():
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("folder", nargs="?", default="data/docs")
    i.add_argument("--refresh", action="store_true", help="ignore the web cache")
    a = sub.add_parser("ask")
    a.add_argument("question")
    args = p.parse_args()

    if args.cmd == "ingest":
        print(f"Indexed {ingest(args.folder, args.refresh)} chunks")
    else:
        print(json.dumps(answer(args.question), indent=2))


if __name__ == "__main__":
    main()
