#!/usr/bin/env python3
"""
Local offline judge for chat benchmarks using vLLM.LLM directly.
No API server required. Supports AlpacaEval, Arena-Hard, and MT-Bench.
"""
import argparse
import json
import os
import re
import ast
import time
import logging
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


class _SafeFormatDict(dict):
    def __missing__(self, key):
        return ""

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

# ==================== AlpacaEval ====================

ALPACA_EVAL_SYSTEM = "You are a highly efficient assistant, who evaluates and selects the best large language model (LLMs) based on the quality of their responses to a given instruction. This process will be used to create a leaderboard reflecting the most accurate and human-preferred answers."

ALPACA_EVAL_USER = """I require a leaderboard for various large language models. I'll provide you with prompts given to these models and their corresponding outputs. Your task is to assess these responses, and select the model that produces the best output from a human perspective.
## Instruction

{
    "instruction": \"\"\"__INSTRUCTION__\"\"\",
}

## Model Outputs

Here are the unordered outputs from the models. Each output is associated with a specific model, identified by a unique model identifier.
{
    {
        "model_identifier": "m",
        "output": \"\"\"__OUTPUT_1__\"\"\"
    },
    {
        "model_identifier": "M",
        "output": \"\"\"__OUTPUT_2__\"\"\"
    }
}

## Task

Evaluate the models based on the quality and relevance of their outputs, and select the model that generated the best output. Answer by providing the model identifier of the best model. We will use your output as the name of the best model, so make sure your output only contains one of the following model identifiers and nothing else (no quotes, no spaces, no new lines, ...): m or M.
## Best Model Identifier"""

ALPACA_EVAL_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json"


def _download_alpaca_eval(dest_path):
    if os.path.isfile(dest_path):
        return dest_path
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    import urllib.request
    logging.info(f"Downloading alpaca_eval reference -> {dest_path}")
    urllib.request.urlretrieve(ALPACA_EVAL_URL, dest_path)
    return dest_path


def _parse_alpaca_verdict(judgment: str):
    """Parse the judge output and return 'm', 'M', or 'unknown'.

    The judge is instructed to output exactly 'm' or 'M' as the model identifier.
    We try exact match first, then look for the last standalone m/M token, then
    fall back to the last non-whitespace character.
    """
    if not judgment:
        return "unknown"
    j = judgment.strip()
    if j == "m":
        return "m"
    if j == "M":
        return "M"
    # Look for the last standalone m/M token
    for tok in reversed(j.split()):
        tok_clean = tok.strip('.,;:!?"\'()[]{}`*')
        if tok_clean == "m":
            return "m"
        if tok_clean == "M":
            return "M"
    # Fallback: last non-whitespace char
    last_char = j.rstrip()[-1] if j.rstrip() else ""
    if last_char == "m":
        return "m"
    if last_char == "M":
        return "M"
    return "unknown"


def _truncate_to_token_limit(tokenizer, text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    return tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)


def _build_alpaca_prompt_fitted(tokenizer, instruction, output_1, output_2, max_model_len, reserve_gen_tokens=16):
    """Build AlpacaEval judge prompt, truncating fields if needed to fit max_model_len."""
    template_slack = 384
    budget = max_model_len - reserve_gen_tokens - template_slack
    if budget < 256:
        raise ValueError(f"max_model_len={max_model_len} too small for AlpacaEval judge prompts")

    inst, o1, o2 = instruction, output_1, output_2
    truncated = False
    for _ in range(48):
        prompt = _build_alpaca_prompt(tokenizer, inst, o1, o2)
        n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
        if n_tok <= max_model_len - reserve_gen_tokens:
            return prompt, truncated

        truncated = True
        inst_len = len(tokenizer.encode(inst, add_special_tokens=False))
        o1_len = len(tokenizer.encode(o1, add_special_tokens=False))
        o2_len = len(tokenizer.encode(o2, add_special_tokens=False))
        total = inst_len + o1_len + o2_len
        if total <= 0:
            break
        scale = max(0.5, (budget / max(n_tok, 1)) * 0.95)
        inst = _truncate_to_token_limit(tokenizer, instruction, max(64, int(inst_len * scale)))
        o1 = _truncate_to_token_limit(tokenizer, output_1, max(64, int(o1_len * scale)))
        o2 = _truncate_to_token_limit(tokenizer, output_2, max(64, int(o2_len * scale)))

    prompt = _build_alpaca_prompt(tokenizer, inst, o1, o2)
    n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
    if n_tok > max_model_len - reserve_gen_tokens:
        per_field = max(64, (budget - 256) // 3)
        inst = _truncate_to_token_limit(tokenizer, instruction, per_field)
        o1 = _truncate_to_token_limit(tokenizer, output_1, per_field)
        o2 = _truncate_to_token_limit(tokenizer, output_2, per_field)
        prompt = _build_alpaca_prompt(tokenizer, inst, o1, o2)
        truncated = True
    return prompt, truncated


def _build_alpaca_prompt(tokenizer, instruction, output_1, output_2):
    """Build a chat-templated prompt for AlpacaEval pairwise judging.

    Position is fixed: output_1 is shown as model 'm', output_2 as model 'M'.
    Caller controls which side (student/reference) is in which slot.
    """
    user_prompt = (ALPACA_EVAL_USER
                   .replace("__INSTRUCTION__", instruction)
                   .replace("__OUTPUT_1__", output_1)
                   .replace("__OUTPUT_2__", output_2))
    messages = [
        {"role": "system", "content": ALPACA_EVAL_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def _fit_chat_prompt(tokenizer, messages, max_model_len, reserve_gen_tokens=256):
    """Truncate chat messages until prompt fits max_model_len."""
    msgs = [dict(m) for m in messages]
    truncated = False
    for _ in range(64):
        prompt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
        if n_tok <= max_model_len - reserve_gen_tokens:
            return prompt, truncated

        truncated = True
        user_msg = msgs[-1]["content"]
        user_ids = tokenizer.encode(user_msg, add_special_tokens=False)
        if len(user_ids) <= 128:
            break
        new_len = max(128, int(len(user_ids) * 0.85))
        msgs[-1]["content"] = tokenizer.decode(user_ids[:new_len], skip_special_tokens=True)

    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    return prompt, truncated


def judge_alpacaeval(llm, tokenizer, args):
    """Judge AlpacaEval: compare student outputs against reference outputs.

    Professional protocol:
      - Position swap (symmetric): each pair is judged twice, once with student
        in slot 'm' and once in slot 'M'.  This removes systematic position
        bias of the judge model (typically 5-15%).
      - Robust instruction matching: strip whitespace, fall back to exact match.
      - Track ties / unparseable verdicts separately from wins/losses.
      - Report per-direction win rates as diagnostics.

    The reported win_rate is the average over both directions, with ties
    counted as 0.5 win.
    """
    third_party_dir = args.third_party_dir
    swap = bool(getattr(args, "alpaca_swap", True))
    length_penalty_alpha = float(getattr(args, "alpaca_length_penalty", 0.0))

    # Load student outputs
    with open(args.student_output, 'r') as f:
        student_outputs = json.load(f)
    logging.info(f"Loaded {len(student_outputs)} student outputs")

    # Load reference outputs (alpaca_eval reference baseline)
    local_ref = os.path.join(third_party_dir, "alpaca_eval", "src", "alpaca_eval",
                             "evaluators_configs", "alpaca_eval_gpt4", "data", "alpaca_eval.json")
    cache_ref = os.path.join(third_party_dir, "alpaca_eval", "alpaca_eval.json")
    ref_path = local_ref if os.path.isfile(local_ref) else _download_alpaca_eval(cache_ref)
    with open(ref_path, 'r') as f:
        ref_data = json.load(f)

    # Build reference map with both raw and stripped keys for robust matching
    ref_map = {}
    ref_map_stripped = {}
    for d in ref_data:
        instr = d["instruction"]
        ref_map[instr] = d.get("output", "")
        ref_map_stripped[instr.strip()] = d.get("output", "")

    # Build paired (student, reference) records
    paired = []
    n_skipped = 0
    for item in student_outputs:
        instruction = item["instruction"]
        student_ans = item["output"]
        ref_ans = ref_map.get(instruction)
        if ref_ans is None:
            ref_ans = ref_map_stripped.get(instruction.strip())
        if not ref_ans:
            n_skipped += 1
            logging.warning(f"No reference for instruction: {instruction[:50]}...")
            continue
        paired.append({"instruction": instruction, "student": student_ans, "reference": ref_ans})

    if n_skipped:
        logging.warning(f"Skipped {n_skipped}/{len(student_outputs)} samples lacking reference")

    max_model_len = int(getattr(args, "max_model_len", 16384))

    # Build prompts.  For position swap, each pair contributes two prompts.
    prompts = []
    prompt_meta = []  # list of (pair_idx, student_slot)  student_slot in {'m','M'}
    n_truncated = 0
    for idx, p in enumerate(paired):
        # Direction 1: student in slot 'm', reference in slot 'M'
        prompt, was_trunc = _build_alpaca_prompt_fitted(
            tokenizer, p["instruction"], p["student"], p["reference"], max_model_len
        )
        n_truncated += int(was_trunc)
        prompts.append(prompt)
        prompt_meta.append((idx, "m"))
        if swap:
            # Direction 2: student in slot 'M', reference in slot 'm'
            prompt, was_trunc = _build_alpaca_prompt_fitted(
                tokenizer, p["instruction"], p["reference"], p["student"], max_model_len
            )
            n_truncated += int(was_trunc)
            prompts.append(prompt)
            prompt_meta.append((idx, "M"))

    if n_truncated:
        logging.warning(
            f"AlpacaEval: truncated {n_truncated}/{len(prompts)} judge prompts to fit "
            f"max_model_len={max_model_len}"
        )

    logging.info(f"AlpacaEval: judging {len(paired)} pairs (swap={swap}, total prompts={len(prompts)})")

    # Generate.  Judge should output exactly 'm' or 'M' (1 token), then stop.
    sampling_params = SamplingParams(temperature=0.0, max_tokens=8)
    outputs = llm.generate(prompts, sampling_params)
    judgments = [out.outputs[0].text for out in outputs]

    # Aggregate per-pair scores
    # For each pair, store: list of (student_slot, parsed_verdict) for each direction
    per_pair = [[] for _ in paired]
    for (pair_idx, student_slot), judgment in zip(prompt_meta, judgments):
        verdict = _parse_alpaca_verdict(judgment)
        per_pair[pair_idx].append({
            "student_slot": student_slot,
            "judgment": judgment,
            "verdict": verdict,
        })

    # Score each pair: win = 1 if judge picks student's slot, 0 if picks reference's slot,
    # 0.5 if unknown.  Final pair score = mean over directions (1 or 2).
    n_student_wins_dir = {"m": 0, "M": 0}     # student wins by direction
    n_total_dir = {"m": 0, "M": 0}            # total samples per direction
    n_unknown_dir = {"m": 0, "M": 0}
    pair_scores = []
    pair_scores_lc = []
    results = []
    for p, dirs in zip(paired, per_pair):
        dir_scores = []
        for d in dirs:
            slot = d["student_slot"]
            v = d["verdict"]
            n_total_dir[slot] += 1
            if v == "unknown":
                n_unknown_dir[slot] += 1
                dir_scores.append(0.5)
            elif v == slot:  # judge picked student's slot
                n_student_wins_dir[slot] += 1
                dir_scores.append(1.0)
            else:
                dir_scores.append(0.0)
        pair_score = sum(dir_scores) / len(dir_scores) if dir_scores else 0.0
        pair_scores.append(pair_score)

        student_len = max(1, len(tokenizer.encode(p["student"], add_special_tokens=False)))
        reference_len = max(1, len(tokenizer.encode(p["reference"], add_special_tokens=False)))
        rel_excess = max(0.0, (student_len - reference_len) / reference_len)
        penalty = min(1.0, length_penalty_alpha * rel_excess)
        pair_score_lc = max(0.0, min(1.0, pair_score - penalty))
        pair_scores_lc.append(pair_score_lc)

        results.append({
            "instruction": p["instruction"],
            "student_output": p["student"],
            "reference_output": p["reference"],
            "student_length": student_len,
            "reference_length": reference_len,
            "length_penalty": penalty,
            "directions": dirs,
            "pair_score": pair_score,
            "pair_score_lc": pair_score_lc,
        })

    total = len(pair_scores)
    win_rate = sum(pair_scores) / total if total else 0.0
    n_wins = sum(1 for s in pair_scores if s > 0.5)
    n_losses = sum(1 for s in pair_scores if s < 0.5)
    n_ties = sum(1 for s in pair_scores if s == 0.5)
    length_controlled_winrate = (sum(pair_scores_lc) / total) if total else 0.0

    # Per-direction diagnostics
    diagnostics = {
        "swap_enabled": swap,
        "n_skipped_no_reference": n_skipped,
        "n_truncated_prompts": n_truncated,
        "win_rate_when_student_in_m": (n_student_wins_dir["m"] / n_total_dir["m"]
                                        if n_total_dir["m"] else None),
        "win_rate_when_student_in_M": (n_student_wins_dir["M"] / n_total_dir["M"]
                                        if n_total_dir["M"] else None),
        "n_unknown_m": n_unknown_dir["m"],
        "n_unknown_M": n_unknown_dir["M"],
        "n_total_m": n_total_dir["m"],
        "n_total_M": n_total_dir["M"],
        "length_penalty_alpha": length_penalty_alpha,
        "avg_student_length": (sum(r["student_length"] for r in results) / total) if total else None,
        "avg_reference_length": (sum(r["reference_length"] for r in results) / total) if total else None,
        "avg_length_penalty": (sum(r["length_penalty"] for r in results) / total) if total else None,
    }

    logging.info(f"AlpacaEval win_rate (debiased) = {win_rate:.4f}  "
                 f"(W={n_wins}, L={n_losses}, T={n_ties}, total={total})")
    logging.info(
        f"AlpacaEval length_controlled_winrate = {length_controlled_winrate:.4f} "
        f"(alpha={length_penalty_alpha:.4f})"
    )
    if swap:
        wm = diagnostics["win_rate_when_student_in_m"]
        wM = diagnostics["win_rate_when_student_in_M"]
        logging.info(f"  Direction m: student_win={wm:.4f}  ({n_student_wins_dir['m']}/{n_total_dir['m']})")
        logging.info(f"  Direction M: student_win={wM:.4f}  ({n_student_wins_dir['M']}/{n_total_dir['M']})")
        logging.info(f"  Position bias estimate: {(wm - wM):+.4f} (>0 means judge favors slot m)")

    out_path = args.output_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            "win_rate": win_rate,
            "length_controlled_winrate": length_controlled_winrate,
            "wins": n_wins,
            "losses": n_losses,
            "ties": n_ties,
            "total": total,
            "diagnostics": diagnostics,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    logging.info(f"Saved AlpacaEval results to {out_path}")
    return win_rate


# ==================== Arena-Hard ====================

ARENA_HARD_SYSTEM_PROMPT = "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user prompt displayed below. You will be given assistant A's answer and assistant B's answer. Your job is to evaluate which assistant's answer is better.\n\nBegin your evaluation by generating your own answer to the prompt. You must provide your answers before judging any answers.\n\nWhen evaluating the assistants' answers, compare both assistants' answers with your answer. You must identify and correct any mistakes or inaccurate information.\n\nThen consider if the assistant's answers are helpful, relevant, and concise. Helpful means the answer correctly responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more than one interpretation, it is more helpful and appropriate to ask for clarifications or more information from the user than providing an answer based on assumptions. Relevant means all parts of the response closely connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or excessive.\n\nThen consider the creativity and novelty of the assistant's answers when needed. Finally, identify any missing important information in the assistants' answers that would be beneficial to include when responding to the user prompt.\n\nAfter providing your explanation, you must output only one of the following choices as your final verdict with a label:\n\n1. Assistant A is significantly better: [[A>>B]]\n2. Assistant A is slightly better: [[A>B]]\n3. Tie, relatively the same: [[A=B]]\n4. Assistant B is slightly better: [[B>A]]\n5. Assistant B is significantly better: [[B>>A]]\n\nExample output: \"My final verdict is tie: [[A=B]]\"."

ARENA_REGEX_PATTERNS = [
    re.compile(r"\[\[([AB<>=]+)\]\]"),
    re.compile(r"\[([AB<>=]+)\]"),
]


def _parse_arena_score(judgment):
    for pattern in ARENA_REGEX_PATTERNS:
        matches = pattern.findall(judgment.upper())
        matches = [m for m in matches if m != ""]
        if matches:
            return matches[-1].strip()
    return None


def _arena_score_to_value(score):
    """Convert Arena-Hard score label to numeric value for student (A=student)."""
    mapping = {
        "A>>B": 2, "A>B": 1, "A=B": 0, "B>A": -1, "B>>A": -2,
    }
    return mapping.get(score, 0)


def judge_arena_hard(llm, tokenizer, args):
    """Judge Arena-Hard: pairwise compare student vs baseline."""
    third_party_dir = args.third_party_dir

    # Load student answers
    student_path = args.student_output
    student_answers = {}
    with open(student_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                student_answers[d["uid"]] = d

    # Load baseline answers
    baseline_path = args.baseline_path
    baseline_answers = {}
    with open(baseline_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                baseline_answers[d["uid"]] = d

    # Load questions for category info
    questions_path = os.path.join(third_party_dir, "arena-hard-auto", "data",
                                  "arena-hard-v2.0", "question.jsonl")
    questions = {}
    with open(questions_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                questions[d["uid"]] = d

    # Build judge prompts
    prompts = []
    valid_uids = []
    for uid, student_ans in student_answers.items():
        if uid not in baseline_answers:
            continue
        baseline_ans = baseline_answers[uid]
        question = questions.get(uid, {})
        prompt_text = question.get("prompt", "")

        user_prompt = f"<|User Prompt|>\n{prompt_text}\n\n<|The Start of Assistant A's Answer|>\n{student_ans['messages'][-1]['content']}\n<|The End of Assistant A's Answer|>\n\n<|The Start of Assistant B's Answer|>\n{baseline_ans['messages'][-1]['content']}\n<|The End of Assistant B's Answer|>"

        messages = [
            {"role": "system", "content": ARENA_HARD_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(formatted)
        valid_uids.append(uid)

    logging.info(f"Arena-Hard: judging {len(prompts)} pairs")

    # Generate judgments
    sampling_params = SamplingParams(temperature=0.0, max_tokens=4096)
    outputs = llm.generate(prompts, sampling_params)
    judgments_text = [out.outputs[0].text for out in outputs]

    # Parse scores
    scores = []
    results = []
    for uid, judgment in zip(valid_uids, judgments_text):
        score_label = _parse_arena_score(judgment)
        score_val = _arena_score_to_value(score_label) if score_label else 0
        scores.append(score_val)
        results.append({
            "uid": uid,
            "judgment": judgment,
            "score_label": score_label,
            "score_value": score_val,
        })

    avg_score = sum(scores) / len(scores) if scores else 0
    win_rate = sum(1 for s in scores if s > 0) / len(scores) if scores else 0
    logging.info(f"Arena-Hard: avg score={avg_score:.3f}, win rate={win_rate:.4f} ({sum(1 for s in scores if s > 0)}/{len(scores)})")

    out_path = args.output_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({"avg_score": avg_score, "win_rate": win_rate,
                    "total": len(scores), "results": results},
                  f, indent=2, ensure_ascii=False)
    logging.info(f"Saved Arena-Hard results to {out_path}")
    return win_rate


# ==================== MT-Bench ====================

MT_BENCH_SINGLE_SYSTEM = "Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please rate the response on a scale of 1 to 9, where 1 is the poorest and 9 is the best. You should strictly follow the format: \"[[rating]]\", e.g., \"[[5]]\"."

one_score_pattern = re.compile(r"\[\[([0-9]+)\]\]")
one_score_pattern_backup = re.compile(r"\[([0-9]+)\]")


def judge_mt_bench(llm, tokenizer, args):
    """Judge MT-Bench: single-answer rating on 1-9 scale."""
    third_party_dir = args.third_party_dir

    # Load questions
    questions_path = os.path.join(third_party_dir, "FastChat", "fastchat", "llm_judge",
                                  "data", "mt_bench", "question.jsonl")
    questions = {}
    with open(questions_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                questions[d["question_id"]] = d

    # Load judge prompt templates
    judge_prompts_path = os.path.join(third_party_dir, "FastChat", "fastchat", "llm_judge",
                                      "data", "judge_prompts.jsonl")
    judge_prompts = {}
    with open(judge_prompts_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                judge_prompts[d["name"]] = d

    single_prompt = judge_prompts["single-v1"]
    single_mt_prompt = judge_prompts["single-v1-multi-turn"]
    single_math = judge_prompts.get("single-math-v1", single_prompt)
    single_math_mt = judge_prompts.get("single-math-v1-multi-turn", single_mt_prompt)

    # Category -> prompt mapping
    math_categories = {"math", "reasoning", "coding"}

    def _get_prompt_template(category, turn_num):
        is_math = category in math_categories
        is_mt = turn_num > 1
        if is_math and is_mt:
            return single_math_mt
        elif is_math:
            return single_math
        elif is_mt:
            return single_mt_prompt
        else:
            return single_prompt

    # Load student answers
    student_path = args.student_output
    student_answers = {}
    with open(student_path, 'r') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                student_answers[d["question_id"]] = d

    # Build prompts for each turn
    prompts = []
    meta = []  # (question_id, turn)
    max_model_len = int(getattr(args, "max_model_len", 16384))
    n_truncated = 0
    for qid, answer in student_answers.items():
        question = questions.get(qid)
        if question is None:
            continue
        category = question.get("category", "general")
        turns = answer.get("choices", [{}])[0].get("turns", [])
        for turn_idx, turn_ans in enumerate(turns):
            turn_num = turn_idx + 1
            tmpl = _get_prompt_template(category, turn_num)
            system_prompt = tmpl["system_prompt"]
            prompt_fmt = tmpl["prompt_template"]

            format_kwargs = {
                "question": question["turns"][0] if len(question.get("turns", [])) > 0 else "",
                "answer": turn_ans,
                "question_1": question["turns"][0] if len(question.get("turns", [])) > 0 else "",
                "answer_1": turns[0] if len(turns) > 0 else "",
                "question_2": question["turns"][1] if len(question.get("turns", [])) > 1 else "",
                "answer_2": turn_ans,
                "ref_answer_1": "",
                "ref_answer_2": "",
            }
            user_prompt = prompt_fmt.format_map(_SafeFormatDict(format_kwargs))

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            formatted, was_trunc = _fit_chat_prompt(
                tokenizer, messages, max_model_len, reserve_gen_tokens=2048
            )
            n_truncated += int(was_trunc)
            prompts.append(formatted)
            meta.append((qid, turn_num))

    if n_truncated:
        logging.warning(
            f"MT-Bench: truncated {n_truncated}/{len(prompts)} judge prompts to fit "
            f"max_model_len={max_model_len}"
        )

    logging.info(f"MT-Bench: judging {len(prompts)} turns across {len(student_answers)} questions")

    # Generate judgments
    sampling_params = SamplingParams(temperature=0.0, max_tokens=2048)
    outputs = llm.generate(prompts, sampling_params)
    judgments_text = [out.outputs[0].text for out in outputs]

    # Parse scores
    turn_scores = {}  # qid -> {1: score, 2: score}
    results = []
    for (qid, turn_num), judgment in zip(meta, judgments_text):
        match = one_score_pattern.search(judgment)
        if not match:
            match = one_score_pattern_backup.search(judgment)
        rating = int(match.group(1)) if match else -1

        if qid not in turn_scores:
            turn_scores[qid] = {}
        turn_scores[qid][turn_num] = rating

        results.append({
            "question_id": qid,
            "turn": turn_num,
            "judgment": judgment,
            "score": rating,
        })

    # Compute averages
    turn1_scores = [v[1] for v in turn_scores.values() if 1 in v and v[1] > 0]
    turn2_scores = [v[2] for v in turn_scores.values() if 2 in v and v[2] > 0]
    avg_t1 = sum(turn1_scores) / len(turn1_scores) if turn1_scores else 0
    avg_t2 = sum(turn2_scores) / len(turn2_scores) if turn2_scores else 0
    avg_total = (avg_t1 + avg_t2) / 2 if (turn1_scores and turn2_scores) else avg_t1

    logging.info(f"MT-Bench: turn1={avg_t1:.2f}, turn2={avg_t2:.2f}, avg={avg_total:.2f}")

    out_path = args.output_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({"avg_turn1": avg_t1, "avg_turn2": avg_t2, "avg_total": avg_total,
                    "results": results},
                  f, indent=2, ensure_ascii=False)
    logging.info(f"Saved MT-Bench results to {out_path}")
    return avg_total


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge_model_path", type=str, required=True, help="Path to judge model")
    parser.add_argument("--benchmark", type=str, required=True,
                        choices=["alpacaeval", "arena-hard", "mt-bench"])
    parser.add_argument("--student_output", type=str, required=True,
                        help="Path to student model outputs from generate step")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save judgment results")
    parser.add_argument("--third_party_dir", type=str, default="third_party/evals")
    parser.add_argument("--baseline_path", type=str, default="",
                        help="Path to baseline model answers (required for arena-hard)")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--alpaca_swap", type=int, default=1,
                        help="AlpacaEval: 1=run position-swap (recommended), 0=disable")
    parser.add_argument("--alpaca_length_penalty", type=float, default=0.0,
                        help="AlpacaEval: length penalty alpha for length-controlled winrate")
    args = parser.parse_args()
    args.alpaca_swap = bool(args.alpaca_swap)

    if args.benchmark == "arena-hard" and not args.baseline_path:
        # Try to find a default baseline
        default_baseline = os.path.join(args.third_party_dir, "arena-hard-auto", "data",
                                        "arena-hard-v2.0", "model_answer", "o3-mini-2025-01-31.jsonl")
        if os.path.isfile(default_baseline):
            args.baseline_path = default_baseline
            logging.info(f"Using default baseline: {default_baseline}")
        else:
            logging.error("--baseline_path is required for arena-hard. No default baseline found.")
            return

    logging.info(f"Loading judge model: {args.judge_model_path}")
    llm = LLM(
        model=args.judge_model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.judge_model_path)

    if args.benchmark == "alpacaeval":
        judge_alpacaeval(llm, tokenizer, args)
    elif args.benchmark == "arena-hard":
        judge_arena_hard(llm, tokenizer, args)
    elif args.benchmark == "mt-bench":
        judge_mt_bench(llm, tokenizer, args)


if __name__ == "__main__":
    main()
