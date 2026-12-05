#!/usr/bin/env python3
"""Generate rejected (negative) responses from a warmup model for offline DPO training.

Reads the openr1_8k normalized parquet, runs vLLM to generate one response per
prompt (per shard), and writes JSONL with DPO pairs in LlamaFactory format:
  {"conversations": [...], "chosen": {...}, "rejected": {...}}

Supports sharding for parallel generation across multiple GPUs:
  --shard_idx 0 --num_shards 8   (processes 1/8 of the data)

Usage:
  python3 generate_rejected_openr1.py \
      --model_path <hf_model> \
      --data_path data/train_openr1_8k/train_openr1_8k_normalized_full.parquet \
      --output_path /path/to/output_shard0.jsonl \
      --shard_idx 0 --num_shards 8 \
      --max_new_tokens 8192 --temperature 1.0 --top_p 0.9 \
      --gpu_memory_utilization 0.85 --batch_size 128
"""

import argparse
import json
import os

import pandas as pd
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def build_prompt(tokenizer, user_content: str) -> str:
    """Apply chat template to a single user message with system prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="HuggingFace model path or merged checkpoint")
    parser.add_argument("--data_path", required=True, help="Parquet with 'prompt' and 'target' columns")
    parser.add_argument("--output_path", required=True, help="Output JSONL for DPO pairs")
    parser.add_argument("--shard_idx", type=int, default=0, help="Shard index (0-based)")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=-1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=128, help="Prompts per vLLM generate call")
    parser.add_argument("--limit", type=int, default=-1, help="Only process N prompts in this shard (-1 = all)")
    args = parser.parse_args()

    # Load data
    df = pd.read_parquet(args.data_path)
    print(f"[gen] Loaded {len(df)} total rows from {args.data_path}")

    # Shard: select rows for this shard
    total = len(df)
    shard_size = (total + args.num_shards - 1) // args.num_shards
    start_row = args.shard_idx * shard_size
    end_row = min(start_row + shard_size, total)
    df = df.iloc[start_row:end_row].reset_index(drop=True)

    if args.limit > 0:
        df = df.head(args.limit)

    print(f"[gen] Shard {args.shard_idx}/{args.num_shards}: rows [{start_row}, {end_row}) = {len(df)} prompts")

    # Load tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build prompts via chat template
    prompts = [build_prompt(tokenizer, row["prompt"]) for _, row in df.iterrows()]

    # Build chosen messages (system + user + assistant with target)
    chosen_messages = []
    for _, row in df.iterrows():
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["target"]},
        ]
        chosen_messages.append(msgs)

    # Init vLLM
    llm = LLM(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        dtype="bfloat16",
    )

    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    # Generate in batches
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    n_written = 0

    for start in range(0, len(prompts), args.batch_size):
        end = min(start + args.batch_size, len(prompts))
        batch_prompts = prompts[start:end]
        batch_chosen = chosen_messages[start:end]

        outputs = llm.generate(batch_prompts, sampling_params)

        for output, chosen_msg in zip(outputs, batch_chosen):
            rejected_text = output.outputs[0].text.strip()

            # Build LlamaFactory DPO format
            prompt_msgs = []
            chosen_resp = None
            for m in chosen_msg:
                if m["role"] == "assistant":
                    chosen_resp = m["content"]
                else:
                    tag = "human" if m["role"] == "user" else ("system" if m["role"] == "system" else m["role"])
                    prompt_msgs.append({"from": tag, "value": m["content"]})

            pair = {
                "conversations": prompt_msgs,
                "chosen": {"from": "gpt", "value": chosen_resp or ""},
                "rejected": {"from": "gpt", "value": rejected_text},
            }
            with open(args.output_path, "a") as f:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            n_written += 1

        print(f"[gen] {end}/{len(prompts)} prompts done ({n_written} pairs written)")

    print(f"[gen] Done. {n_written} DPO pairs saved to {args.output_path}")


if __name__ == "__main__":
    main()
