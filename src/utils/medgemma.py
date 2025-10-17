from typing import Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

def load_medgemma(repo: str, device: str = "cuda", load_4bit: bool = False):
    quant = None
    if load_4bit and device == "cuda" and BitsAndBytesConfig is not None:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(repo)
    if quant:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16", device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16" if device=="cuda" else torch.float32, device_map="auto" if device=="cuda" else None)
        if device != "cuda":
            model = model.to("cpu")
    model.eval()
    return tok, model

def generate_medgemma(model, tokenizer, prompt: str, device: str = "cuda") -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=0.0)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    # try to extract after "Final answer:" if present
    if "Final answer:" in text:
        return text.split("Final answer:")[-1]
    return text
