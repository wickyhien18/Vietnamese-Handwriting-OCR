"""Turn CTC log-probabilities into text, with the KenLM language model when it is available."""

from __future__ import annotations

from src.ocr.decode import ctc_beam_search_decode

# Chosen on the validation split (notebook ocr_07).
ALPHA, BETA, BEAM_WIDTH = 0.5, 2.0, 100


def make_decoder(chars, lm_path=None, unigrams_path=None):
    """Return a function mapping a (T, classes) log-probability array to a string.

    Without lm_path this is the project's own beam search (no extra packages).
    """
    if lm_path is None:
        idx2char = {i: c for i, c in enumerate(chars, start=1)}
        return lambda log_probs: ctc_beam_search_decode(log_probs, idx2char)[0]

    from pyctcdecode import build_ctcdecoder

    with open(unigrams_path, encoding="utf-8") as handle:
        unigrams = handle.read().split()
    decoder = build_ctcdecoder([""] + list(chars), lm_path, unigrams, alpha=ALPHA, beta=BETA)
    return lambda log_probs: decoder.decode(log_probs, beam_width=BEAM_WIDTH)
