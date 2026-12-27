"""Compare reading the 90 real photos with and without line splitting.

Usage: python scripts/eval_split.py --real-dir <handwriting-test folder> [--lm models/wiki_vi_3gram.bin]
"Wrapped" photos are those marked xuong_dong in label_review.csv; "clean" ones are single lines.
"""

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.eval.align import edit_distance  # noqa: E402
from src.ocr.lm_decode import make_decoder  # noqa: E402
from src.ocr.model import load_model  # noqa: E402
from src.ocr.preprocess import clean_image, compute_cnn_output_length, image_to_array  # noqa: E402
from src.ocr.deskew import load_photo  # noqa: E402
from src.ocr.split_lines import line_images  # noqa: E402


def norm(text):
    """Lowercase, no punctuation: the same rule as the main real-photo score."""
    text = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text).lower())
    return " ".join(text.split())


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--real-dir", required=True)
parser.add_argument("--ckpt", default=str(ROOT / "models" / "best_crnn.pth"))
parser.add_argument("--vocab", default=str(ROOT / "models" / "vocab.json"))
parser.add_argument("--lm", default=None)
parser.add_argument("--unigrams", default=str(ROOT / "models" / "unigrams.txt"))
parser.add_argument("--no-deskew", action="store_true")
args = parser.parse_args()

with open(os.path.join(args.real_dir, "real_dataset_index.jsonl"), encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]
with open(os.path.join(args.real_dir, "label_review.csv"), encoding="utf-8-sig", newline="") as handle:
    status = {row["id"]: row["status"] for row in csv.DictReader(handle)}

device = "cuda" if torch.cuda.is_available() else "cpu"
model, chars = load_model(args.ckpt, args.vocab, device)
decode = make_decoder(chars, args.lm, args.unigrams)


def read(line):
    array = image_to_array(clean_image(line), 48)
    with torch.no_grad():
        out = model(torch.from_numpy(array)[None, None].to(device))[:, 0]
    return decode(out[: compute_cnn_output_length(array.shape[1])].cpu().numpy())


results, shown = [], [0]
for rec in records:
    path = os.path.join(args.real_dir, rec["image_path"])
    photo = load_photo(path, level=not args.no_deskew)
    lines = line_images(photo) or [photo]
    whole = read(photo)
    split = " ".join(read(line) for line in lines) if len(lines) > 1 else whole
    if status[rec["id"]] == "xuong_dong" and len(lines) > 1 and shown[0] < 4:  # inspect a few cuts
        shown[0] += 1
        print(rec["image_path"], "\n  truth:", rec["gt_text"], "\n  whole:", whole)
        for n, line in enumerate(lines, 1):
            print("  line %d:" % n, read(line))
    results.append((status[rec["id"]], rec["id"], len(lines), norm(rec["gt_text"]), norm(whole), norm(split)))

for name, keep in (("wrapped", ("xuong_dong",)), ("clean", ("khop", "khac_hoa_thuong"))):
    group = [r for r in results if r[0] in keep]
    total = sum(len(r[3]) for r in group)
    before = sum(edit_distance(r[4], r[3]) for r in group) / total
    after = sum(edit_distance(r[5], r[3]) for r in group) / total
    cut = [r[1] for r in group if r[2] > 1]
    print("%s: %d photos | CER whole %.2f%% -> split %.2f%% | photos cut: %d" % (name, len(group), 100 * before, 100 * after, len(cut)))
    if name == "clean" and cut:
        print("  single-line photos that were cut:", ", ".join(cut))
