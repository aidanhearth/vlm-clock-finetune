"""LoRA fine-tuning of an open vision-language model in plain PyTorch.

Features: bf16 autocast, gradient checkpointing, gradient accumulation, cosine LR with warmup,
grad-norm clipping, periodic generation-based validation (exact-match on val), best-checkpoint
selection on val only, JSONL metrics log, peak-memory and throughput tracking, optional DDP
(launch with `torchrun --nproc_per_node=N train.py ...`).

Example:
  python train.py --model Qwen/Qwen3-VL-4B-Instruct --data data/clocks --run runs/E1 \
      --lora-r 16 --lr 2e-4 --epochs 1 --batch 8 --accum 2 --targets llm
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from clocks import score, summarize
from common import (GenCollator, JsonlImageDataset, TrainCollator, classify_linear_modules, generate_batch,
                    load_model_and_processor)


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(path: Path, rec: dict):
    if is_main():
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


@torch.no_grad()
def validate(model, processor, ds, batch, max_items=None):
    model.eval()
    rows = []
    loader = DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=GenCollator(processor), num_workers=2)
    for enc in loader:
        for r in generate_batch(model, processor, enc):
            rows.append(dict(r, **score(r["pred"], r["answer"])))
        if max_items and len(rows) >= max_items:
            break
    model.train()
    return summarize(rows), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--targets", default="llm", help="comma list of: llm, vision, projector")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default 2*r")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; overrides epochs if >0")
    ap.add_argument("--n-train", type=int, default=0, help="use only the first N training rows (data-size ablation)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--image-side", type=int, default=448)
    ap.add_argument("--min-pixels", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=0)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    else:
        device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(a.seed + (dist.get_rank() if ddp else 0))
    random.seed(a.seed)

    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    mlog = run / "metrics.jsonl"
    if is_main() and mlog.exists():
        mlog.unlink()
    (run / "config.json").write_text(json.dumps(vars(a), indent=2)) if is_main() else None

    t_load = time.time()
    model, processor = load_model_and_processor(a.model, device, image_side=a.image_side,
                                                min_pixels=a.min_pixels or None, max_pixels=a.max_pixels or None)
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model

    groups = classify_linear_modules(model)
    wanted = [g.strip() for g in a.targets.split(",") if g.strip()]
    target_modules = sorted({n for g in wanted for n in groups[g]})
    if not target_modules:
        raise SystemExit(f"no LoRA targets found for {wanted}; groups sizes: { {k: len(v) for k, v in groups.items()} }")
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha or 2 * a.lora_r, lora_dropout=a.lora_dropout,
                     target_modules=target_modules, bias="none")
    model = get_peft_model(model, cfg)
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):  # harmless with non-reentrant checkpointing
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(mlog, {"event": "setup", "trainable_params": trainable, "total_params": total,
               "trainable_pct": round(100 * trainable / total, 4), "lora_modules": len(target_modules),
               "groups": {k: len(v) for k, v in groups.items()}, "load_sec": round(time.time() - t_load, 1),
               "device": device, "torch": torch.__version__})

    train_ds = JsonlImageDataset(a.data, a.train_split, limit=a.n_train or None)
    val_ds = JsonlImageDataset(a.data, a.val_split, limit=a.val_limit or None)
    sampler = DistributedSampler(train_ds, shuffle=True, seed=a.seed) if ddp else None
    loader = DataLoader(train_ds, batch_size=a.batch, shuffle=sampler is None, sampler=sampler,
                        collate_fn=TrainCollator(processor), num_workers=a.workers, drop_last=True,
                        persistent_workers=a.workers > 0)
    steps_per_epoch = len(loader) // a.accum
    total_steps = a.max_steps or max(1, int(steps_per_epoch * a.epochs))
    warmup = max(1, int(total_steps * a.warmup))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.999),
                            fused=device.startswith("cuda"))

    def lr_at(step):
        if step < warmup:
            return a.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    train_model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device]) if ddp else model

    # step-0 validation = the base model (LoRA B matrices start at zero)
    best = -1.0
    if is_main():
        s0, _ = validate(model, processor, val_ds, a.eval_batch)
        log(mlog, {"event": "val", "step": 0, **s0})
        best = s0["exact"]

    step, micro, epoch = 0, 0, 0
    tok_count, sample_count = 0, 0
    t0 = time.time()
    t_last = t0
    loss_acc = 0.0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    train_model.train()
    done = False
    while not done:
        if sampler:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                                enabled=device.startswith("cuda")):
                out = train_model(**batch)
                loss = out.loss / a.accum
            loss.backward()
            loss_acc += loss.item()
            tok_count += int(batch["attention_mask"].sum())
            sample_count += batch["input_ids"].shape[0]
            micro += 1
            if micro % a.accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                now = time.time()
                rec = {"event": "train", "step": step, "epoch": round(step / max(1, steps_per_epoch), 3),
                       "loss": round(loss_acc, 5), "lr": lr_at(step - 1), "grad_norm": round(gnorm, 4),
                       "samples_per_sec": round(sample_count / (now - t0), 2),
                       "tokens_per_sec": round(tok_count / (now - t0), 1), "elapsed_sec": round(now - t0, 1)}
                if device.startswith("cuda"):
                    rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                log(mlog, rec)
                t_last = now
            loss_acc = 0.0
            if is_main() and (step % a.eval_every == 0 or step == total_steps):
                s, _ = validate(model, processor, val_ds, a.eval_batch)
                log(mlog, {"event": "val", "step": step, **s})
                model.save_pretrained(run / "checkpoint-last")
                if s["exact"] > best:
                    best = s["exact"]
                    model.save_pretrained(run / "checkpoint-best")
                    log(mlog, {"event": "save_best", "step": step, "val_exact": s["exact"]})
            if step >= total_steps:
                done = True
                break
        epoch += 1

    if is_main():
        if not (run / "checkpoint-best").exists():  # never beat the base model on val -> keep last anyway
            model.save_pretrained(run / "checkpoint-best")
        summary = {"run": run.name, "steps": step, "train_sec": round(time.time() - t0, 1), "best_val_exact": best,
                   "samples_seen": sample_count, "trainable_params": trainable}
        if device.startswith("cuda"):
            summary["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            summary["gpu"] = torch.cuda.get_device_name()
        (run / "train_summary.json").write_text(json.dumps(summary, indent=2))
        log(mlog, {"event": "done", **summary})
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
