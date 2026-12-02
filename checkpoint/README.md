---
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags: [lora, vision-language, analog-clock, qwen3_5]
---

# Clock-reading LoRA for Qwen3.5-4B (run E4)

LoRA adapter (r=16, α=32) on every linear layer of the language model **and** the vision encoder + merger of
`Qwen/Qwen3.5-4B`. Trained one epoch on 20k synthetic clocks + 6,936 real clock photos (TickTockVQA train) +
1,000 no-clock negatives. Answers `HH:MM` (12-hour) or `No clock`.

Held-out exact-match (base → this adapter): real photos 22.5% → 37.0% (within 5 min 48.0% → 70.7%);
unseen synthetic styles 20.5% → 78.9%; blank images answered with a time 100% → 0%.
Known weakness: strongly distorted dials from another renderer (36.5% with the language-only adapter, 17.0% here).

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="bfloat16").cuda()
model = PeftModel.from_pretrained(model, "<folder with adapter_config.json + adapter_model.safetensors from the v1.0 release>")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
# prompt: "What time does this clock show? Answer with the time only, in 12-hour HH:MM format."
# use apply_chat_template(..., enable_thinking=False); see evaluate.py in the repo
```

Versions: torch 2.15.0+cu132, transformers 5.25.0, peft 0.22.0. Weights: `adapter_model.safetensors` in the [v1.0 release](https://github.com/aidanhearth/vlm-clock-finetune/releases/tag/v1.0) (sha256 8db62da36f737b451a706360ec03bf19b1a32509bde0f1dcaf72aec1e5d26686).
