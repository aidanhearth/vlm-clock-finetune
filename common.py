"""Shared pieces: dataset, collators (loss only on the answer), model + LoRA setup, batched generation."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

VISION_KEYS = ("visual", "vision_tower", "vision_model", "vision_encoder", "image_encoder")
PROJECTOR_KEYS = ("merger", "multi_modal_projector", "mm_projector", "connector", "deepstack")
LLM_LINEAR_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class JsonlImageDataset(Dataset):
    def __init__(self, root: str | Path, split: str, limit: int | None = None):
        self.root = Path(root)
        self.rows = [json.loads(l) for l in (self.root / f"{split}.jsonl").read_text().splitlines() if l.strip()]
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"image": Image.open(self.root / r["image"]).convert("RGB"), "question": r["question"],
                "answer": r["answer"], "idx": i, "path": r["image"]}


def messages(question: str, answer: str | None = None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


class TrainCollator:
    """Right-padded batch; labels are -100 everywhere except the assistant answer (+ its end-of-turn tokens)."""

    def __init__(self, processor, check_first: bool = True):
        self.p = processor
        self.tok = processor.tokenizer
        self.checked = not check_first
        self.end_of_turn = self._end_of_turn()

    def _end_of_turn(self) -> str:
        """Text the chat template puts right after an assistant answer (e.g. '<|im_end|>\\n').
        Training text = exact inference prompt + answer + this, so train and test formats can never drift,
        whatever the template does with thinking blocks in history."""
        probe = "QZXJ7"
        full = self.p.apply_chat_template(messages("q", probe), tokenize=False, enable_thinking=False)
        tail = full[full.rfind(probe) + len(probe):]
        return tail if tail.strip() else (self.tok.eos_token or "")

    def __call__(self, batch):
        prompts = [self.p.apply_chat_template(messages(b["question"]), tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False) for b in batch]
        fulls = [pr + b["answer"] + self.end_of_turn for pr, b in zip(prompts, batch)]
        suffix_lens = [len(self.tok(fu[len(pr):], add_special_tokens=False)["input_ids"]) for pr, fu in zip(prompts, fulls)]
        self.tok.padding_side = "right"
        enc = self.p(text=fulls, images=[[b["image"]] for b in batch], return_tensors="pt", padding=True)
        labels = torch.full_like(enc["input_ids"], -100)
        lengths = enc["attention_mask"].sum(1).tolist()
        for i, (L, n) in enumerate(zip(lengths, suffix_lens)):
            labels[i, L - n:L] = enc["input_ids"][i, L - n:L]
        if not self.checked:  # one-time sanity check: decoded supervised tokens == answer suffix
            got = self.tok.decode(labels[0][labels[0] != -100])
            want = fulls[0][len(prompts[0]):]
            if got.strip() != want.strip():
                raise ValueError(f"label mask mismatch: got {got!r} want {want!r}")
            self.checked = True
        enc["labels"] = labels
        return enc


class GenCollator:
    def __init__(self, processor):
        self.p = processor
        self.tok = processor.tokenizer

    def __call__(self, batch):
        prompts = [self.p.apply_chat_template(messages(b["question"]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for b in batch]
        self.tok.padding_side = "left"
        enc = self.p(text=prompts, images=[[b["image"]] for b in batch], return_tensors="pt", padding=True)
        enc["meta"] = [{"idx": b["idx"], "answer": b["answer"], "path": b["path"]} for b in batch]
        return enc


def classify_linear_modules(model):
    """Split nn.Linear module names into vision / projector / llm groups (lm_head excluded)."""
    groups = {"vision": [], "projector": [], "llm": []}
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear) or name.endswith("lm_head"):
            continue
        low = name.lower()
        if any(k in low for k in PROJECTOR_KEYS):
            groups["projector"].append(name)
        elif any(k in low for k in VISION_KEYS):
            groups["vision"].append(name)
        else:  # "all-linear" on the language model (covers q/k/v/o, MLP, and linear-attention projections)
            groups["llm"].append(name)
    return groups


def check_pixel_budget(processor, lo: int, hi: int):
    """Fail fast if the visual-token cap did not take effect (a huge photo would otherwise OOM mid-training)."""
    ip = processor.image_processor
    if not hasattr(ip, "merge_size"):
        return
    from PIL import Image
    out = ip(images=[Image.new("RGB", (4000, 3000))], return_tensors="pt")
    if "image_grid_thw" not in out:
        return
    t, h, w = out["image_grid_thw"][0].tolist()
    patch = getattr(ip, "patch_size", 14)
    pixels = h * w * patch * patch
    if pixels > hi * 1.05:
        raise RuntimeError(f"pixel cap not applied: 4000x3000 image -> {pixels} px (cap {hi})")


def load_model_and_processor(model_id: str, device: str, dtype=torch.bfloat16, image_side: int | None = None,
                             min_pixels: int | None = None, max_pixels: int | None = None):
    """min/max_pixels bound the visual token budget (Qwen-style: pixels / (patch*merge)^2 tokens per image).
    Defaults: min = max = image_side^2. Qwen3.x uses patch 16 x merge 2, so keep budgets multiples of 32*32."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    if (image_side or min_pixels or max_pixels) and hasattr(processor, "image_processor"):
        ip = processor.image_processor
        lo = min_pixels or (image_side * image_side)
        hi = max_pixels or (image_side * image_side)
        for attr, val in (("min_pixels", lo), ("max_pixels", hi)):  # older processors
            if hasattr(ip, attr):
                setattr(ip, attr, val)
        size = getattr(ip, "size", None)
        if isinstance(size, dict) and "shortest_edge" in size and "longest_edge" in size:
            ip.size = {"shortest_edge": lo, "longest_edge": hi}
        elif size is not None and hasattr(size, "shortest_edge") and hasattr(size, "longest_edge"):
            # transformers v5: SizeDict object (not a dict); shortest/longest_edge are pixel-count bounds
            size.shortest_edge, size.longest_edge = lo, hi
        check_pixel_budget(processor, lo, hi)
        if hasattr(ip, "do_image_splitting"):  # tiling processors (Idefics3/SmolVLM): one global view only
            ip.do_image_splitting = False
    if device == "cpu":
        dtype = torch.float32  # CPU smoke tests: bf16 matmuls are very slow on CPU
    attn = "sdpa"
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, attn_implementation=attn)
    model.to(device)
    return model, processor


@torch.no_grad()
def generate_batch(model, processor, enc, max_new_tokens=12):
    meta = enc.pop("meta")
    dev = next(model.parameters()).device
    enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                             pad_token_id=processor.tokenizer.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    texts = processor.batch_decode(gen, skip_special_tokens=True)
    return [dict(m, pred=t.strip()) for m, t in zip(meta, texts)]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")
