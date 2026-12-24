"""Cut a photo with several handwritten lines into one image per line (no training needed).

Works on ink strokes (connected components) instead of empty rows, so lines that touch can still
be separated. Strokes cut off by the top or bottom edge (bits of neighbouring lines) are ignored.
A one-line photo is returned unchanged.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

WORK_WIDTH = 1200     # detection runs on a copy at most this wide
INK_RATIO = 0.6       # ink is darker than this fraction of the local paper brightness
RULE_LENGTH = 45      # straight horizontal runs at least this long are ruled lines
BODY_HEIGHT = 0.55    # strokes this tall (relative to a letter) decide where the lines are
CENTER_GAP = 0.45     # vertical jump between stroke centres that starts a new group
LINE_DISTANCE = 0.75  # groups closer than this many letter heights are one line
LINE_INK = 0.03       # a line holds at least this fraction of the ink of the biggest line
MIN_DENSITY = 0.35    # ink per unit of width, relative to the main line (rows of tone marks are sparse)
MAX_INDENT = 0.35     # a wrapped line starts near the left end of the main line (a lone "y" tail does not)
TALL_STROKE = 0.6    # a line has at least one stroke this tall (a lone tone mark does not)
SAME_ROWS = 0.4       # groups overlapping this much vertically are the same line


def _analyse(gray: Image.Image):
    """Return (ink mask, labels, list of label-id groups, one per line), on the working copy."""
    scale = min(1.0, WORK_WIDTH / gray.width)
    work = gray.resize((round(gray.width * scale), max(1, round(gray.height * scale))), Image.Resampling.BILINEAR)
    background = np.maximum(np.asarray(work.filter(ImageFilter.GaussianBlur(25)), np.float32), 1.0)
    ink = np.asarray(work, np.float32) / background < INK_RATIO
    ink &= ~ndimage.binary_opening(ink, structure=np.ones((1, RULE_LENGTH)))
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    boxes = ndimage.find_objects(labels)
    height, width = ink.shape

    strokes = []   # (label, top, bottom, left, right, area)
    for label, box in enumerate(boxes, start=1):
        rows, cols = box
        area = int((labels[box] == label).sum())
        if area >= 12 and cols.stop - cols.start > 2:
            strokes.append((label, rows.start, rows.stop, cols.start, cols.stop, area))
    if not strokes:
        return scale, labels, []

    tall = [s[2] - s[1] for s in strokes if s[5] >= 40]
    letter = float(np.percentile(tall, 75)) if tall else float(height)
    # Tall hair-thin strokes are margin rules or the paper edge.
    strokes = [s for s in strokes if not (s[2] - s[1] > 1.2 * letter and s[4] - s[3] < 0.15 * (s[2] - s[1]))]
    # Low strokes on the top or bottom edge belong to a neighbouring line.
    edge = max(3, int(0.025 * height))
    strokes = [s for s in strokes if not ((s[1] <= edge or s[2] >= height - edge) and s[2] - s[1] < letter * 1.2)]
    body = [s for s in strokes if s[2] - s[1] >= BODY_HEIGHT * letter]
    if not body:
        return scale, labels, []

    # Undo a slight tilt: keep the slope that packs the stroke centres most tightly into rows.
    xs = np.array([(s[3] + s[4]) / 2 for s in body])
    ys = np.array([(s[1] + s[2]) / 2 for s in body])
    weights = np.array([s[5] for s in body], float)
    slopes = np.linspace(-0.05, 0.05, 41)
    bins = max(4.0, letter / 3)

    def sharpness(slope):
        y = ys - slope * xs
        hist = np.histogram(y, bins=np.arange(y.min(), y.max() + 2 * bins, bins), weights=weights)[0]
        return float((hist ** 2).sum()) - abs(slope)

    slope = max(slopes, key=sharpness)
    level = ys - slope * xs

    order = np.argsort(level)
    groups = [[order[0]]]
    for i in order[1:]:
        if level[i] - level[groups[-1][-1]] > CENTER_GAP * letter:
            groups.append([i])
        else:
            groups[-1].append(i)

    def centre(group):
        return float(np.average(level[group], weights=weights[group]))

    while len(groups) > 1:
        gaps = [centre(groups[i + 1]) - centre(groups[i]) for i in range(len(groups) - 1)]
        i = int(np.argmin(gaps))
        if gaps[i] >= LINE_DISTANCE * letter:
            break
        groups[i:i + 2] = [groups[i] + groups[i + 1]]

    tops = np.array([s[1] for s in body]) - slope * xs
    bottoms = np.array([s[2] for s in body]) - slope * xs
    heights = bottoms - tops

    def rows_of(group):
        return float(np.median(tops[group])), float(np.median(bottoms[group]))

    i = 0
    while i < len(groups) - 1:   # e.g. upper and lower fragments of faint cursive writing
        (a0, a1), (b0, b1) = rows_of(groups[i]), rows_of(groups[i + 1])
        if min(a1, b1) - max(a0, b0) > SAME_ROWS * min(a1 - a0, b1 - b0):
            groups[i:i + 2] = [groups[i] + groups[i + 1]]
            i = 0
        else:
            i += 1

    totals = [weights[g].sum() for g in groups]
    groups = [g for g, t in zip(groups, totals)
              if t >= LINE_INK * max(totals) and heights[g].max() >= TALL_STROKE * letter]
    lefts = np.array([s[3] for s in body])
    rights = np.array([s[4] for s in body])
    main = max(groups, key=lambda g: weights[g].sum())
    main_left, main_width = lefts[main].min(), rights[main].max() - lefts[main].min()

    def density(group):
        return weights[group].sum() / max(1, rights[group].max() - lefts[group].min())

    # Rejected groups are not lost: their strokes join the nearest line below.
    groups = [g for g in groups
              if g is main or (density(g) >= MIN_DENSITY * density(main)
                               and lefts[g].min() <= main_left + MAX_INDENT * main_width)]
    centres = [centre(g) for g in groups]
    lines = [[body[i][0] for i in g] for g in groups]

    # Dots and tone marks join the nearest line.
    used = {label for line in lines for label in line}
    for s in strokes:
        if s[0] in used:
            continue
        y = (s[1] + s[2]) / 2 - slope * (s[3] + s[4]) / 2
        k = int(np.argmin([abs(y - c) for c in centres]))
        if abs(y - centres[k]) <= 1.2 * letter:
            lines[k].append(s[0])
    return scale, labels, lines


def _load(img_path) -> Image.Image:
    with Image.open(img_path) as img:
        return ImageOps.exif_transpose(img).convert("L")


def line_images(gray: Image.Image) -> list[Image.Image]:
    """One image per line, with the ink of every other line painted out. Empty for one line."""
    scale, labels, lines = _analyse(gray)
    if len(lines) < 2:
        return []
    paper = int(np.percentile(np.asarray(gray), 75))
    full = np.asarray(Image.fromarray(labels.astype(np.int32)).resize(gray.size, Image.Resampling.NEAREST))
    grow = max(3, int(round(3 / scale)) | 1)
    every = np.isin(full, np.arange(1, labels.max() + 1))
    boxes = ndimage.find_objects(full)
    out = []
    for line in lines:
        own = np.isin(full, line)
        other = ndimage.maximum_filter(every & ~own, size=grow) & ~ndimage.maximum_filter(own, size=3)
        pixels = np.where(other, paper, np.asarray(gray)).astype(np.uint8)
        rows = np.where(own.any(axis=1))[0]
        pad = int(0.15 * (rows[-1] - rows[0]))
        # Columns come from the real strokes only, so a stray dot far away does not widen the crop.
        spans = [boxes[label - 1] for label in line if boxes[label - 1] is not None]
        tallest = max(r.stop - r.start for r, _ in spans)
        real = [c for r, c in spans if r.stop - r.start >= 0.4 * tallest]
        side = tallest // 2
        left = max(min(c.start for c in real) - side, 0)
        right = max(c.stop for c in real) + side
        out.append(Image.fromarray(pixels[max(rows[0] - pad, 0):rows[-1] + pad + 1, left:right]))
    return out


def split_lines(img_path) -> list:
    """Return [img_path] for a one-line photo, else one PIL image per line, top to bottom."""
    return line_images(_load(img_path)) or [img_path]
