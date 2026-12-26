"""Optional post-OCR corrector: a ViT5 model fine-tuned to fix letters and tone marks (v2).

Needs `transformers` and the fine-tuned model folder (config.json, model.safetensors).
On the 201 test lines it lowers CER from 6.26% to 6.01%.
"""

from __future__ import annotations

import math
import unicodedata

BASE_MODEL = "VietAI/vit5-base"   # the tokenizer comes from the base model
TAU = 0.92                        # chosen on the validation split
MAX_LENGTH = 128


def load_vit5_corrector(model_dir: str, device: str = "cpu", tokenizer_name: str = BASE_MODEL):
    """Return a function that takes one OCR line and returns the corrected line."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast

    # AutoTokenizer fails on this model with newer transformers, so read tokenizer.json directly.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).float().to(device).eval()

    def correct(text: str) -> str:
        if not text.strip():
            return text
        enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        with torch.no_grad():
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], num_beams=4,
                                 max_length=MAX_LENGTH, return_dict_in_generate=True, output_scores=True)
        new = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)[0]
        new = " ".join(unicodedata.normalize("NFC", new).split())
        confident = math.exp(out.sequences_scores[0].item()) >= TAU
        # A large change in length usually means invented text.
        similar_length = abs(len(new) - len(text)) <= 0.2 * len(text)
        return new if confident and similar_length else text

    return correct
