import argparse

from common import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--repeat", type=int, required=True)
args = parser.parse_args()
raise SystemExit(
    evaluate([(2, 12, 4, 0, 64), (3, 16, 4, 251, 128), (4, 32, 8, 2047, 128)], 5105, args.output, args.repeat)
)
