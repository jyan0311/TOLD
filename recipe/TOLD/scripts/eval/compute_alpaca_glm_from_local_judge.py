#!/usr/bin/env python3
"""Convert local swap-based judge JSON to alpaca_eval annotations and compute GLM length-controlled winrate.

Usage:
  python compute_alpaca_glm_from_local_judge.py \
    --local_judge_json outputs/fastchat_eval_dpo_1p5b_e3/alpacaeval_judge_dpo_1p5b_e3.json \
    --output_json outputs/fastchat_eval_dpo_1p5b_e3/alpacaeval_glm_from_local_dpo_1p5b_e3.json \
    --model_name dpo_1p5b_e3 \
    --baseline_name gpt4_1106_preview \
    --annotator_name local_qwen30b_judge \
    --glm_name length_controlled_v1
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from alpaca_eval.metrics.glm_winrate import get_length_controlled_winrate


def convert_local_judge_to_annotations(results: list[dict]) -> list[dict]:
    """Convert local swap-based judge results to alpaca_eval annotation format.

    Local format: each result has 'directions' with two entries:
      - {student_slot: 'm', verdict: 'M'|'m'|'unknown'}  (student in position m)
      - {student_slot: 'M', verdict: 'm'|'M'|'unknown'}  (student in position M)

    AlpacaEval format: each annotation has:
      - instruction, output_1 (baseline), output_2 (student), preference (1 or 2)
      - generator_1 (baseline name), generator_2 (model name), annotator
    """
    annotations = []
    for i, r in enumerate(results):
        instruction = r["instruction"]
        baseline_output = r["reference_output"]
        student_output = r["student_output"]

        # Determine preference from swap-based verdicts
        # We have two comparisons with swapped positions
        # student_slot='m' means student is in position m (output_m)
        # verdict='M' means position M's output is preferred
        # So if student_slot='m' and verdict='M', student (in m) lost -> preference=1 (baseline)
        # If student_slot='m' and verdict='m', student (in m) won -> preference=2 (student)
        votes_for_student = 0
        votes_for_baseline = 0
        for d in r.get("directions", []):
            slot = d["student_slot"]
            verdict = d["verdict"]
            if verdict == "unknown":
                continue
            # If student is in slot X and verdict is X, student won
            if slot == verdict:
                votes_for_student += 1
            else:
                votes_for_baseline += 1

        # Convert to continuous preference [0,1] where 1=student wins
        if votes_for_student + votes_for_baseline == 0:
            continue  # skip unknown
        preference = votes_for_student / (votes_for_student + votes_for_baseline)

        # alpaca_eval expects preference as: 1 = output_1 (baseline) preferred, 2 = output_2 (student) preferred
        # For continuous: preference value between 1 and 2
        # 1.0 = baseline always wins, 2.0 = student always wins, 1.5 = tie
        ae_preference = 1.0 + preference  # maps [0,1] -> [1,2]

        annotations.append({
            "instruction": instruction,
            "output_1": baseline_output,
            "output_2": student_output,
            "preference": ae_preference,
            "generator_1": "gpt4_1106_preview",  # will be overridden
            "generator_2": "model",  # will be overridden
            "annotator": "local_qwen30b_judge",  # will be overridden
        })

    return annotations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_judge_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_annotations", default=None, help="Optional: save intermediate annotations JSON")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--baseline_name", default="gpt4_1106_preview")
    parser.add_argument("--annotator_name", default="local_qwen30b_judge")
    parser.add_argument("--glm_name", default="length_controlled_v1")
    args = parser.parse_args()

    with open(args.local_judge_json) as f:
        data = json.load(f)

    results = data["results"]
    print(f"[glm] converting: {args.local_judge_json}")

    annotations = convert_local_judge_to_annotations(results)

    # Set proper names
    for a in annotations:
        a["generator_1"] = args.baseline_name
        a["generator_2"] = args.model_name
        a["annotator"] = args.annotator_name

    df = pd.DataFrame(annotations)

    # Save intermediate annotations if requested
    if args.output_annotations:
        df.to_json(args.output_annotations, orient="records", indent=2)
        print(f"[glm] saved annotations: {args.output_annotations}")

    # Compute GLM length-controlled winrate
    metrics = get_length_controlled_winrate(
        annotations=df,
        glm_name=args.glm_name,
        save_weights_dir=None,  # don't save weights
        is_add_glm_preference_inplace=False,
    )

    # Convert numpy types to native Python for JSON serialization
    def to_native(obj):
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [to_native(v) for v in obj]
        return obj

    result = {
        "source": "alpaca_eval.metrics.get_length_controlled_winrate",
        "glm_name": args.glm_name,
        "model_name": args.model_name,
        "baseline_name": args.baseline_name,
        "annotator_name": args.annotator_name,
        "n_annotations": int(len(annotations)),
        "metrics": to_native(metrics),
        "note": "win_rate / length_controlled_winrate here are percentage scale (0-100).",
    }

    with open(args.output_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    print(f"[done] GLM result saved: {args.output_json}")


if __name__ == "__main__":
    main()
