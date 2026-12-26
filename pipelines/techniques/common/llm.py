"""Small local LLM used by HyDE and RAPTOR. Set LLM_DEVICE=cpu or cuda to override."""
import gc, os
from functools import lru_cache

def default_device():
    import torch
    big = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 6e9
    return os.environ.get("LLM_DEVICE") or ("cuda" if big else "cpu")

@lru_cache(maxsize=1)
def load(model, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    lm = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    return AutoTokenizer.from_pretrained(model), lm.to(device).eval()

def generate(model, device, system, prompt, max_tokens):
    import torch
    tok, lm = load(model, device)
    inputs = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    with torch.no_grad():
        out = lm.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                          repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def free():
    import torch
    load.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
