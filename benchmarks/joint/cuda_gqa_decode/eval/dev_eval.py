import argparse

from common import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--mode", required=True)
args = parser.parse_args()
raise SystemExit(
    evaluate([(1, 8, 2, 31, 64), (2, 32, 8, 1024, 128)], 173, args.output, 0 if args.mode == "test" else 1)
)
