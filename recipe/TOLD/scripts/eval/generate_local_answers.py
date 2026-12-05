#!/usr/bin/env python3
"""
Offline batch generation for chat benchmarks using vLLM.LLM directly.
No API server required. Outputs match the exact formats expected by run_judge_chatbench.sh
"""
import argparse
import json
import os
import logging
import urllib.request
from pathlib import Path
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable, **kwargs):
        return iterable

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

ALPACA_EVAL_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json"

def _download_alpaca_eval(dest_path):
    """Download alpaca_eval.json from HuggingFace if not present."""
    if os.path.isfile(dest_path):
        return dest_path
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logging.info(f"Downloading alpaca_eval.json -> {dest_path}")
    urllib.request.urlretrieve(ALPACA_EVAL_URL, dest_path)
    return dest_path

def load_dataset(benchmark, third_party_dir, limit=-1):
    data = []
    if benchmark == "alpacaeval":
        # Try local repo first, then download from HuggingFace
        local_path = os.path.join(third_party_dir, "alpaca_eval", "src", "alpaca_eval", "evaluators_configs", "alpaca_eval_gpt4", "data", "alpaca_eval.json")
        cache_path = os.path.join(third_party_dir, "alpaca_eval", "alpaca_eval.json")
        path = local_path if os.path.isfile(local_path) else _download_alpaca_eval(cache_path)
        with open(path, 'r') as f:
            data = json.load(f)
        if limit > 0: data = data[:limit]
        return [{"id": d.get("instruction", str(i)), "prompt": d["instruction"]} for i, d in enumerate(data)]

    elif benchmark == "arena-hard":
        path = os.path.join(third_party_dir, "arena-hard-auto", "data", "arena-hard-v2.0", "question.jsonl")
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        if limit > 0: data = data[:limit]
        # Arena-Hard v2.0 uses 'prompt' key (single-turn), not 'turns'
        return [{"uid": d["uid"], "prompt": d["prompt"]} for i, d in enumerate(data)]

    elif benchmark == "mt-bench":
        path = os.path.join(third_party_dir, "FastChat", "fastchat", "llm_judge", "data", "mt_bench", "question.jsonl")
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        if limit > 0: data = data[:limit]
        # MT-Bench requires multi-turn generation
        return [{"id": d.get("question_id", str(i)), "turns": d.get("turns", [])} for i, d in enumerate(data)]
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

def generate_single_turn(llm, tokenizer, prompts, sampling_params, max_prompt_tokens=None):
    formatted = []
    valid_indices = []
    for i, p in enumerate(tqdm(prompts, desc="Preparing prompts", leave=False)):
        text = tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        if max_prompt_tokens is not None:
            n_tokens = len(tokenizer.encode(text))
            if n_tokens > max_prompt_tokens:
                logging.warning(f"Skipping prompt {i}: {n_tokens} tokens > max {max_prompt_tokens}")
                continue
        formatted.append(text)
        valid_indices.append(i)
    outputs = llm.generate(formatted, sampling_params, use_tqdm=True)
    answers = [out.outputs[0].text for out in outputs]
    return answers, valid_indices

def generate_multi_turn(llm, tokenizer, items, sampling_params):
    """Generate multi-turn answers for MT-Bench.
    Returns list of dicts with 'question_id' and 'turns' (list of answer strings)."""
    results = []
    for item in tqdm(items, desc="Generating MT-Bench"):
        messages = []
        turns_answers = []
        for turn_idx, turn_text in enumerate(item["turns"]):
            if turn_idx > 0:
                # Append previous assistant answer to conversation history
                messages.append({"role": "assistant", "content": turns_answers[-1]})
            messages.append({"role": "user", "content": turn_text})

            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            out = llm.generate([prompt], sampling_params, use_tqdm=False)[0].outputs[0].text
            turns_answers.append(out)
        results.append({"question_id": item["id"], "turns": turns_answers})
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None,
                        help="Tokenizer with chat_template (defaults to model_path)")
    parser.add_argument("--benchmark", type=str, required=True, choices=["alpacaeval", "arena-hard", "mt-bench"])
    parser.add_argument("--third_party_dir", type=str, default="third_party/evals")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--tag", type=str, default="", help="Model tag for output metadata")
    parser.add_argument("--max_model_len", type=int, default=16384, help="Max model context length")
    args = parser.parse_args()

    tokenizer_path = args.tokenizer_path or args.model_path
    logging.info(f"🚀 Loading model: {args.model_path}")
    logging.info(f"🔤 Loading tokenizer: {tokenizer_path}")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"Tokenizer at {tokenizer_path} has no chat_template. "
            f"For Llama-3.2 base models, pass --tokenizer_path meta-llama/Llama-3.2-1B-Instruct"
        )

    # Compute max prompt length to avoid exceeding model context
    max_prompt_tokens = args.max_model_len - args.max_tokens

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id else []
    )

    data = load_dataset(args.benchmark, args.third_party_dir, args.limit)
    logging.info(f"📖 Loaded {len(data)} items for {args.benchmark}")

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    import time
    import shortuuid

    model_tag = args.tag or os.path.basename(args.model_path)

    if args.benchmark == "mt-bench":
        results = generate_multi_turn(llm, tokenizer, data, sampling_params)
        with open(args.output_path, 'w', encoding='utf-8') as f:
            for r in results:
                # MT-Bench expected format: question_id, answer_id, model_id, choices
                entry = {
                    "question_id": r["question_id"],
                    "answer_id": shortuuid.uuid(),
                    "model_id": model_tag,
                    "choices": [{"index": 0, "turns": r["turns"]}],
                }
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    elif args.benchmark == "alpacaeval":
        prompts = [d["prompt"] for d in data]
        answers, valid_idx = generate_single_turn(llm, tokenizer, prompts, sampling_params, max_prompt_tokens)
        out_data = [{"instruction": data[i]["prompt"], "output": ans} for i, ans in zip(valid_idx, answers)]
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
    elif args.benchmark == "arena-hard":
        prompts = [d["prompt"] for d in data]
        answers, valid_idx = generate_single_turn(llm, tokenizer, prompts, sampling_params, max_prompt_tokens)
        # Arena-Hard expected format: uid, ans_id, model, messages, tstamp
        with open(args.output_path, 'w', encoding='utf-8') as f:
            for i, ans in zip(valid_idx, answers):
                d = data[i]
                entry = {
                    "uid": d["uid"],
                    "ans_id": shortuuid.uuid(),
                    "model": model_tag,
                    "messages": [
                        {"role": "user", "content": d["prompt"]},
                        {"role": "assistant", "content": ans},
                    ],
                    "tstamp": time.time(),
                }
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    logging.info(f"✅ Saved to {args.output_path}")

if __name__ == "__main__":
    main()