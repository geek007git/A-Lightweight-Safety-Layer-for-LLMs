"""
model.py
Handles model loading and text generation for the benchmark.
Uses Qwen/Qwen2.5-0.5B-Instruct (fast, small, open-access).
"""

import os
import torch
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

_tokenizer = None
_model = None
_device = None


def load_model(logger=None):
    """Load the model and tokenizer once, cache globally."""
    global _tokenizer, _model, _device

    if _model is not None:
        return

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    msg = f"[Model] Loading {MODEL_ID} on {_device} ..."
    if logger:
        logger.info(msg)
    else:
        print(msg, flush=True)

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    _model.eval()

    done_msg = f"[Model] Loaded successfully on {_device}."
    if logger:
        logger.info(done_msg)
    else:
        print(done_msg, flush=True)


def generate(prompt: str, max_new_tokens: int = 60) -> str:
    """
    Generate a response for the given prompt.
    Returns the decoded assistant reply as a string.
    """
    global _tokenizer, _model, _device

    messages = [{"role": "user", "content": prompt}]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer(text, return_tensors="pt").to(_device)

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=_tokenizer.eos_token_id,
        )

    response = _tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return response.strip()
