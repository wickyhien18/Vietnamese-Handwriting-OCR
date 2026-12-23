"""CER/WER of the 48 px model on a split, to check that the repo code matches the notebooks.

Usage: python scripts/eval_ocr.py --index dataset_index.jsonl --splits splits.json --images UIT_ROOT
Expected on val with the language model: CER about 4.67%.
"""

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.eval.align import edit_distance  # noqa: E402
from src.ocr.lm_decode import make_decoder  # noqa: E402
from src.ocr.model import load_model  # noqa: E402
from src.ocr.preprocess import clean_image, image_to_array, pad_line_batch  # noqa: E402


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
parser.add_argument("--splits", required=True)
parser.add_argument("--images", required=True, help="folder that image_path is relative to")
parser.add_argument("--split", default="val", choices=["val", "test"])
parser.add_argument("--ckpt", default=str(ROOT / "models" / "best_crnn.pth"))
parser.add_argument("--vocab", default=str(ROOT / "models" / "vocab.json"))
parser.add_argument("--lm", default=None, help="path to wiki_vi_3gram.bin")
parser.add_argument("--unigrams", default=str(ROOT / "models" / "unigrams.txt"))
args = parser.parse_args()

with open(args.splits, encoding="utf-8") as handle:
    splits = json.load(handle)
with open(args.index, encoding="utf-8") as handle:
    records = [r for r in map(json.loads, filter(str.strip, handle)) if splits.get(r["id"]) == args.split]

device = "cuda" if torch.cuda.is_available() else "cpu"
model, chars = load_model(args.ckpt, args.vocab, device)
decode = make_decoder(chars, args.lm, args.unigrams)

hyps = []
with torch.no_grad():
    for start in range(0, len(records), 32):
        arrays = [image_to_array(clean_image(os.path.join(args.images, r["image_path"])), 48)
                  for r in records[start:start + 32]]
        batch, lengths = pad_line_batch(arrays)
        outputs = model(torch.from_numpy(batch).to(device)).permute(1, 0, 2).cpu().numpy()
        hyps += [norm(decode(outputs[i, :lengths[i]])) for i in range(len(arrays))]

refs = [norm(r["gt_text"]) for r in records]
cer = sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / sum(map(len, refs))
wer = sum(edit_distance(h.split(), r.split()) for h, r in zip(hyps, refs)) / sum(len(r.split()) for r in refs)
print("%s: %d lines | CER %.2f%% | WER %.2f%%" % (args.split, len(refs), 100 * cer, 100 * wer))
