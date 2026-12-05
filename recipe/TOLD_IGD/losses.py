"""SeqKD + token-level Bradley-Terry loss for STN training.

Loss:
    L_total = L_SFT + L_BT

    L_SFT = -E_t[ log π_θ(y^T_t | s_t) ]
    L_BT  = -E_t[ log σ( β · (δ_w − δ_l) ) ]

where δ_w = log π_θ(y^T) − log π_ref(y^T), δ_l = log π_θ(ã) − log π_ref(ã),
and ã is a single negative token sampled at each teacher position (STN).
"""

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding


def seqkd_stn_bt_loss(config, model_output, data: TensorDict, dp_group=None):
    """SeqKD + token-level BT (STN workflow, no rollout)."""
    algo = config.algorithm if hasattr(config, "algorithm") else config.get("algorithm", {})
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 0.1)))
    lambda_sft = float(algo.get("lambda_sft", 1.0))
    lambda_bt = float(algo.get("lambda_bt", 1.0))
    pearson_clip = float(algo.get("pearson_clip", 5.0))
    loss_type = algo.get("spin_loss_type", "sigmoid")

    actor_w = no_padding_2_padding(model_output["log_probs"], data)
    if "log_probs_neg" not in model_output:
        raise KeyError(
            "seqkd_stn_bt_loss requires model_output['log_probs_neg'] "
            "(actor logp on STN negative token)."
        )
    actor_l = no_padding_2_padding(model_output["log_probs_neg"], data)

    pad_keys = ["response_mask", "reference_log_probs_token", "reference_log_probs_token_neg"]
    available = [k for k in pad_keys if k in data.keys()]
    batch = data.select(*available).to_padded_tensor()
    if "reference_log_probs_token" not in batch:
        raise KeyError("seqkd_stn_bt_loss requires data['reference_log_probs_token'].")
    if "reference_log_probs_token_neg" not in batch:
        raise KeyError("seqkd_stn_bt_loss requires data['reference_log_probs_token_neg'].")

    ref_w = batch["reference_log_probs_token"]
    ref_l = batch["reference_log_probs_token_neg"]
    loss_mask = batch["response_mask"].to(actor_w.dtype)

    delta_w = (actor_w - ref_w).clamp(min=-pearson_clip, max=pearson_clip)
    delta_l = (actor_l - ref_l).clamp(min=-pearson_clip, max=pearson_clip)
    n_tok = loss_mask.sum().clamp(min=1.0)

    def _mean(x):
        if x.dim() == 3:
            mask = loss_mask.unsqueeze(-1)
            denom = n_tok * x.shape[-1]
            return (x * mask).sum() / denom
        return (x * loss_mask).sum() / n_tok

    if loss_type == "sigmoid":
        if delta_l.dim() == 3:
            bt_per = -F.logsigmoid(beta * (delta_w.unsqueeze(-1) - delta_l))
        else:
            bt_per = -F.logsigmoid(beta * (delta_w - delta_l))
    elif loss_type == "hinge":
        if delta_l.dim() == 3:
            bt_per = F.relu(1.0 - beta * (delta_w.unsqueeze(-1) - delta_l))
        else:
            bt_per = F.relu(1.0 - beta * (delta_w - delta_l))
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    l_sft = -_mean(actor_w)
    l_bt = _mean(bt_per)
    loss = lambda_sft * l_sft + lambda_bt * l_bt

    with torch.no_grad():
        real_rewards = beta * delta_w
        delta_l_mean = delta_l.mean(dim=-1) if delta_l.dim() == 3 else delta_l
        gen_rewards = beta * delta_l_mean
        reward_acc = ((real_rewards > gen_rewards).float() * loss_mask).sum() / n_tok
        reward_marg = _mean(real_rewards - gen_rewards)

    if not getattr(seqkd_stn_bt_loss, "_debug_printed", False):
        seqkd_stn_bt_loss._debug_printed = True
        print(f"\n{'='*60}")
        print("[DEBUG seqkd_stn_bt_loss] First invocation")
        print(f"  beta={beta}  lambda_sft={lambda_sft}  lambda_bt={lambda_bt}")
        print(f"  L_SFT={l_sft.item():.6f}  L_BT={l_bt.item():.6f}  total={loss.item():.6f}")
        print(f"{'='*60}\n")

    metrics = {
        "actor/total_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/sft_loss": Metric(value=l_sft, aggregation=AggregationType.MEAN),
        "actor/bt_loss": Metric(value=l_bt, aggregation=AggregationType.MEAN),
        "actor/lambda_sft": Metric(value=lambda_sft, aggregation=AggregationType.MEAN),
        "actor/lambda_bt": Metric(value=lambda_bt, aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=_mean(actor_w), aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=_mean(actor_l), aggregation=AggregationType.MEAN),
        "actor/ref_real_logps": Metric(value=_mean(ref_w), aggregation=AggregationType.MEAN),
        "actor/ref_gen_logps": Metric(value=_mean(ref_l), aggregation=AggregationType.MEAN),
        "actor/delta_w_tok": Metric(value=_mean(delta_w).detach(), aggregation=AggregationType.MEAN),
        "actor/delta_l_tok": Metric(value=_mean(delta_l).detach(), aggregation=AggregationType.MEAN),
        "actor/real_rewards": Metric(value=_mean(real_rewards), aggregation=AggregationType.MEAN),
        "actor/gen_rewards": Metric(value=_mean(gen_rewards), aggregation=AggregationType.MEAN),
        "actor/reward_accuracies": Metric(value=reward_acc, aggregation=AggregationType.MEAN),
        "actor/reward_margins": Metric(value=reward_marg, aggregation=AggregationType.MEAN),
    }
    return loss, metrics


def get_loss_fn(loss_mode: str = "told"):
    """Return loss function for suite method.

    - told / seqkd: STN SeqKD (+ optional BT via lambda_bt)
    - gad: online IGD-distill with student rollout
    """
    if loss_mode == "gad":
        from .losses_gad import gad_distill_loss
        return gad_distill_loss
    return seqkd_stn_bt_loss
