"""Write models/vocab.json from the training split (run once).

Usage: python scripts/export_vocab.py --index dataset_index.jsonl --splits splits.json
"""

import argparse
import json
import os
import sys
import unicodedata

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
parser.add_argument("--splits", required=True)
parser.add_argument("--out", default="models/vocab.json")
args = parser.parse_args()

with open(args.splits, encoding="utf-8") as handle:
    splits = json.load(handle)
with open(args.index, encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]
train = [r for r in records if splits.get(r["id"]) == "train"]
if len(train) != 5369:
    sys.exit("expected 5369 training lines, found %d" % len(train))
chars = sorted({c for r in train for c in unicodedata.normalize("NFC", r["gt_text"])})
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", encoding="utf-8") as handle:
    json.dump(chars, handle, ensure_ascii=False)
print("wrote %d characters to %s" % (len(chars), args.out))
