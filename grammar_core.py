"""CPU inference for the Grammar Corrector. No external API receives editor text."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from threading import Lock

MAX_INPUT_TOKENS = 128
MAX_INPUT_CHARS = 1000
MAX_EVAL_ROWS = 20
BASE_MODEL = "google-t5/t5-small"
BASE_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
ADAPTER = Path(__file__).resolve().parent / "grammar_model_lora"

_LOAD_LOCK = Lock()
_GENERATE_LOCK = Lock()

_PROTECTED = re.compile(
    r"https?://[^\s<>\"\u201c\u201d]+"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|(?<![\w-])[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+(?:-[A-Z0-9]+)*(?![\w-])"
    r"|(?<!\w)[$€£₹]?\d+(?:[.,:/-]\d+)*%?(?!\w)"
)


@dataclass(frozen=True)
class Correction:
    text: str
    notice: str | None = None


def _protected_matches(text):
    return [(match.start(), match.group(0).rstrip(".,:;!?)]}")) for match in _PROTECTED.finditer(text)]


def protected_values(text):
    """Keep the literal form, order and multiplicity of supported values."""
    return tuple(value for _, value in _protected_matches(text))


def protect_correction(source, suggestion):
    if not suggestion:
        return Correction(source, "The model returned no text. Your original text was kept.")
    original = protected_values(source)
    proposed = _protected_matches(suggestion)
    inserts = []
    if len(original) == len(proposed):
        for expected, (position, observed) in zip(original, proposed):
            if expected == observed:
                continue
            # The tokenizer may drop a symbol. Restore only the same literal
            # amount, in the same position among all protected values.
            if expected and expected[0] in "$€£₹" and expected[1:] == observed:
                inserts.append((position, expected[0]))
            else:
                break
        else:
            for position, symbol in reversed(inserts):
                suggestion = suggestion[:position] + symbol + suggestion[position:]
            if inserts:
                return Correction(suggestion, "The original currency symbol was preserved.")
            return Correction(suggestion)
    return Correction(source, "The model changed a number, link, email address, or ID. Your original text was kept.")


def validate_input(sentence):
    source = sentence.strip()
    if not source:
        raise ValueError("Enter a sentence to correct.")
    if len(source) > MAX_INPUT_CHARS:
        raise ValueError(f"Use up to {MAX_INPUT_CHARS} characters at a time.")
    return source


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from peft import PeftModel
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    torch.set_num_threads(2)
    tokenizer = T5Tokenizer.from_pretrained(ADAPTER, local_files_only=True)
    base = T5ForConditionalGeneration.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, use_safetensors=True, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    return model, tokenizer


def correct_grammar(sentence, max_tokens=150, protect=True):
    source = validate_input(sentence)
    if not 1 <= max_tokens <= 256:
        raise ValueError("Output length must be between 1 and 256 tokens.")
    import torch

    # Lock even the first load: parallel visitor requests must not load two models.
    with _LOAD_LOCK:
        model, tokenizer = _load_model()
    inputs = tokenizer("fix: " + source, return_tensors="pt")
    if inputs.input_ids.shape[1] > MAX_INPUT_TOKENS:
        raise ValueError("This text is too long for the model. Try a shorter sentence or paragraph.")
    with _GENERATE_LOCK, torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_tokens, num_beams=4)
    suggestion = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    return protect_correction(source, suggestion) if protect else Correction(suggestion)
