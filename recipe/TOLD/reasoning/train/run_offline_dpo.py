#!/usr/bin/env python3
import argparse
import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


@dataclass
class PairSample:
    prompt: str
    chosen: str
    rejected: str


class DPOPairDataset(Dataset):
    def __init__(self, data_path: str):
        rows: list[PairSample] = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                convs = obj.get("conversations", [])
                prompt_parts = []
                for msg in convs:
                    role = msg.get("from", "")
                    content = msg.get("value", "")
                    if role in ("human", "user"):
                        prompt_parts.append(content)
                prompt = "\n".join(prompt_parts) if prompt_parts else ""
                chosen = obj.get("chosen", {}).get("value", "")
                rejected = obj.get("rejected", {}).get("value", "")
                if prompt and chosen and rejected:
                    rows.append(PairSample(prompt=prompt, chosen=chosen, rejected=rejected))
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def encode_pair_side(tokenizer, prompt: str, response: str, max_prompt_length: int, max_response_length: int):
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_prompt_length,
    )["input_ids"]

    response_ids = tokenizer(
        response,
        add_special_tokens=False,
        truncation=True,
        max_length=max(1, max_response_length - 1),
    )["input_ids"]

    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        response_ids = response_ids + [eos_id]

    input_ids = prompt_ids + response_ids
    prompt_len = len(prompt_ids)
    return input_ids, prompt_len


def build_padded_batch(side_encoded, pad_token_id: int, device: torch.device):
    batch_size = len(side_encoded)
    max_len = max(len(x[0]) for x in side_encoded)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    response_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.float32)

    for i, (ids, prompt_len) in enumerate(side_encoded):
        l = len(ids)
        input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :l] = 1

        start = max(prompt_len - 1, 0)
        end = l - 1
        if end > start:
            response_mask[i, start:end] = 1.0

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "response_mask": response_mask.to(device),
    }


def collate_fn_builder(tokenizer, max_prompt_length: int, max_response_length: int, device: torch.device):
    pad_token_id = tokenizer.pad_token_id

    def collate_fn(samples: list[PairSample]):
        chosen_encoded = []
        rejected_encoded = []
        for s in samples:
            chosen_encoded.append(
                encode_pair_side(tokenizer, s.prompt, s.chosen, max_prompt_length=max_prompt_length, max_response_length=max_response_length)
            )
            rejected_encoded.append(
                encode_pair_side(tokenizer, s.prompt, s.rejected, max_prompt_length=max_prompt_length, max_response_length=max_response_length)
            )

        return {
            "chosen": build_padded_batch(chosen_encoded, pad_token_id=pad_token_id, device=device),
            "rejected": build_padded_batch(rejected_encoded, pad_token_id=pad_token_id, device=device),
        }

    return collate_fn


def sequence_logps(model, input_ids, attention_mask, response_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    target = input_ids[:, 1:]

    token_log_probs = F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    masked_token_log_probs = token_log_probs * response_mask
    token_counts = response_mask.sum(dim=-1).clamp(min=1.0)
    seq_log_probs = masked_token_log_probs.sum(dim=-1) / token_counts

    return token_log_probs, seq_log_probs


def save_model(model, tokenizer, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def parse_args():
    p = argparse.ArgumentParser(description="Offline VERL-style SFT+DPO training (no rollout)")
    p.add_argument("--model_path", required=True)
    p.add_argument("--ref_model_path", default="")
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft_weight", type=float, default=1.0)
    p.add_argument("--dpo_weight", type=float, default=1.0)
    p.add_argument("--dpo_loss_type", type=str, choices=["sigmoid", "hinge"], default="sigmoid")
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--max_prompt_length", type=int, default=512)
    p.add_argument("--max_response_length", type=int, default=2048)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--logging_steps", type=int, default=1)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ref_device", type=str, default="",
                    help="Device for ref_model (e.g. cuda:1). Empty string = same as training device.")
    p.add_argument("--gradient_checkpointing", action="store_true",
                    help="Enable gradient checkpointing to reduce activation memory.")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_device = torch.device(args.ref_device) if args.ref_device else device
    ref_model_path = args.ref_model_path or args.model_path

    dataset = DPOPairDataset(args.data_path)
    print(f"[offline_sft_dpo] loaded {len(dataset)} pairs from {args.data_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[offline_sft_dpo] gradient checkpointing enabled")

    ref_model = AutoModelForCausalLM.from_pretrained(
        ref_model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(ref_device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print(f"[offline_sft_dpo] model on {device}, ref_model on {ref_device}")

    collate_fn = collate_fn_builder(
        tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        device=device,
    )

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    update_steps_per_epoch = math.ceil(len(dataloader) / max(1, args.grad_accum))
    total_update_steps = update_steps_per_epoch * args.epochs
    warmup_steps = int(total_update_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, total_update_steps),
    )

    print(
        f"[offline_sft_dpo] start: epochs={args.epochs}, updates/epoch={update_steps_per_epoch}, "
        f"beta={args.beta}, sft_weight={args.sft_weight}, dpo_weight={args.dpo_weight}, dpo_loss_type={args.dpo_loss_type}"
    )

    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    use_autocast = device.type == "cuda"
    for epoch in range(args.epochs):
        for step, batch in enumerate(dataloader):
            chosen = batch["chosen"]
            rejected = batch["rejected"]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
                chosen_tok_logp, pi_chosen = sequence_logps(
                    model,
                    chosen["input_ids"],
                    chosen["attention_mask"],
                    chosen["response_mask"],
                )
                _, pi_rejected = sequence_logps(
                    model,
                    rejected["input_ids"],
                    rejected["attention_mask"],
                    rejected["response_mask"],
                )

                with torch.no_grad():
                    _, ref_chosen = sequence_logps(
                        ref_model,
                        chosen["input_ids"].to(ref_device),
                        chosen["attention_mask"].to(ref_device),
                        chosen["response_mask"].to(ref_device),
                    )
                    _, ref_rejected = sequence_logps(
                        ref_model,
                        rejected["input_ids"].to(ref_device),
                        rejected["attention_mask"].to(ref_device),
                        rejected["response_mask"].to(ref_device),
                    )
                    ref_chosen = ref_chosen.to(device)
                    ref_rejected = ref_rejected.to(device)

                sft_tokens = chosen["response_mask"].sum().clamp(min=1.0)
                l_sft = -(chosen_tok_logp * chosen["response_mask"]).sum() / sft_tokens

                logits = (pi_chosen - pi_rejected) - (ref_chosen - ref_rejected)
                if args.dpo_loss_type == "sigmoid":
                    l_dpo = (-F.logsigmoid(args.beta * logits)).mean()
                else:
                    l_dpo = torch.relu(1.0 - args.beta * logits).mean()

                loss = args.sft_weight * l_sft + args.dpo_weight * l_dpo
                loss = loss / max(1, args.grad_accum)

            loss.backward()

            should_step = ((step + 1) % max(1, args.grad_accum) == 0) or (step + 1 == len(dataloader))
            if should_step:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % max(1, args.logging_steps) == 0:
                    print(
                        f"step:{global_step} epoch:{epoch + 1}/{args.epochs} "
                        f"loss:{(loss.detach() * max(1, args.grad_accum)).item():.6f} "
                        f"lr:{scheduler.get_last_lr()[0]:.3e}"
                    )

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"global_step_{global_step}")
                    save_model(model, tokenizer, ckpt_dir)
                    print(f"[offline_sft_dpo] saved checkpoint: {ckpt_dir}")

    final_dir = os.path.join(args.output_dir, "final")
    save_model(model, tokenizer, final_dir)
    print(f"[offline_sft_dpo] done, final model: {final_dir}")


if __name__ == "__main__":
    main()
