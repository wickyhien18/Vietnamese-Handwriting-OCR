"""Read handwritten line photos.

Usage (from the repository root):
  python scripts/read_image.py photo.jpg
  python scripts/read_image.py folder_of_photos/

Needs models/best_crnn.pth and models/vocab.json. The language model is used when
models/wiki_vi_3gram.bin and models/unigrams.txt exist. With --correct each line also goes through
the ViT5 corrector in models/corrector_vit5/ (about 900 MB).
"""

import argparse
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.ocr.lm_decode import make_decoder  # noqa: E402
from src.ocr.model import load_model  # noqa: E402
from src.ocr.preprocess import clean_image, compute_cnn_output_length, image_to_array  # noqa: E402
from src.ocr.deskew import load_photo  # noqa: E402
from src.ocr.split_lines import line_images  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    models = ROOT / "models"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="an image or a folder of images")
    parser.add_argument("--ckpt", default=models / "best_crnn.pth")
    parser.add_argument("--vocab", default=models / "vocab.json")
    parser.add_argument("--lm", default=models / "wiki_vi_3gram.bin")
    parser.add_argument("--unigrams", default=models / "unigrams.txt")
    parser.add_argument("--no-lm", action="store_true", help="do not use the language model")
    parser.add_argument("--no-split", action="store_true", help="treat every photo as a single line")
    parser.add_argument("--correct", action="store_true", help="also run the ViT5 corrector on every line")
    parser.add_argument("--corrector-dir", default=models / "corrector_vit5")
    parser.add_argument("--no-deskew", action="store_true", help="do not level tilted photos")
    args = parser.parse_args()

    path = Path(args.path)
    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        images = [path]
    if not images or not all(p.is_file() for p in images):
        sys.exit("no image found at %s" % path)
    for needed in (args.ckpt, args.vocab):
        if not Path(needed).is_file():
            sys.exit("missing file: %s" % needed)

    use_lm = not args.no_lm and Path(args.lm).is_file() and Path(args.unigrams).is_file()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, chars = load_model(str(args.ckpt), str(args.vocab), device)
    decode = make_decoder(chars, str(args.lm) if use_lm else None, str(args.unigrams))
    print("language model:", "on" if use_lm else "off", file=sys.stderr)
    correct = None
    if args.correct:
        if not (Path(args.corrector_dir) / "config.json").is_file():
            sys.exit("missing corrector model in %s" % args.corrector_dir)
        from src.corrector.vit5 import load_vit5_corrector

        correct = load_vit5_corrector(str(args.corrector_dir), device)

    with torch.no_grad():
        for image in images:
            texts = []
            photo = load_photo(image, level=not args.no_deskew)
            for line in ([photo] if args.no_split else line_images(photo) or [photo]):
                array = image_to_array(clean_image(line), 48)
                log_probs = model(torch.from_numpy(array)[None, None].to(device))[:, 0]
                log_probs = log_probs[: compute_cnn_output_length(array.shape[1])].cpu().numpy()
                text = unicodedata.normalize("NFC", decode(log_probs))
                texts.append(correct(text) if correct else text)
            print("%s\t%d line(s)\t%s" % (image.name, len(texts), unicodedata.normalize("NFC", " ".join(texts))))


if __name__ == "__main__":
    main()
