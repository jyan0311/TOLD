"""TOLD Chat loss: L_total = L_SFT + L_BT with STN negative-token sampling."""

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding


def _algo_cfg(config):
    return config.algorithm if hasattr(config, "algorithm") else config.get("algorithm", {})


def told_sft_bt_loss(config, model_output, data: TensorDict, dp_group=None):
    """SFT on teacher tokens + token-level Bradley-Terry contrast.

    L_SFT = -E[log π_θ(y_T)]
    L_BT  = -E[log σ(β(δ_w - δ_l))],  δ = clip(log π_θ - log π_ref, ±C)
    L_total = L_SFT + L_BT
    """
    algo = _algo_cfg(config)
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 5.0)))
    delta_clip = float(algo.get("delta_clip", algo.get("igd_pearson_clip", 3.0)))
    loss_type = algo.get("spin_loss_type", "sigmoid")

    actor_w = no_padding_2_padding(model_output["log_probs"], data)
    if "log_probs_neg" not in model_output:
        raise KeyError(
            "told_sft_bt_loss requires model_output['log_probs_neg'] "
            "(actor logp on STN-sampled negative tokens)."
        )
    actor_l = no_padding_2_padding(model_output["log_probs_neg"], data)

    pad_keys = ["response_mask", "is_real", "reference_log_probs_token", "reference_log_probs_token_neg"]
    available = [k for k in pad_keys if k in data.keys()]
    batch = data.select(*available).to_padded_tensor()
    if "reference_log_probs_token" not in batch:
        raise KeyError("told_sft_bt_loss requires data['reference_log_probs_token'].")
    if "reference_log_probs_token_neg" not in batch:
        raise KeyError("told_sft_bt_loss requires data['reference_log_probs_token_neg'].")

    ref_w = batch["reference_log_probs_token"]
    ref_l = batch["reference_log_probs_token_neg"]
    loss_mask = batch["response_mask"].to(actor_w.dtype)

    delta_w = (actor_w - ref_w).clamp(min=-delta_clip, max=delta_clip)
    delta_l = (actor_l - ref_l).clamp(min=-delta_clip, max=delta_clip)

    n_tok = loss_mask.sum().clamp(min=1.0)

    def _mean(x):
        return (x * loss_mask).sum() / n_tok

    if loss_type == "sigmoid":
        bt_per = -F.logsigmoid(beta * (delta_w - delta_l))
    elif loss_type == "hinge":
        bt_per = F.relu(1.0 - beta * (delta_w - delta_l))
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    l_sft = -_mean(actor_w)
    l_bt = _mean(bt_per)
    loss = l_sft + l_bt

    with torch.no_grad():
        real_rewards = beta * delta_w
        gen_rewards = beta * delta_l
        reward_acc = ((real_rewards > gen_rewards).float() * loss_mask).sum() / n_tok
        reward_marg = _mean(real_rewards - gen_rewards)

    if not getattr(told_sft_bt_loss, "_debug_printed", False):
        told_sft_bt_loss._debug_printed = True
        print(f"\n{'=' * 60}")
        print("[DEBUG told_sft_bt_loss] First invocation")
        print(f"  beta={beta}  delta_clip=±{delta_clip}  loss_type={loss_type}")
        print(f"  L_SFT={l_sft.item():.6f}  L_BT={l_bt.item():.6f}  loss={loss.item():.6f}")
        print(f"  delta_w (mean)={_mean(delta_w).item():.4f}  delta_l (mean)={_mean(delta_l).item():.4f}")
        print(f"{'=' * 60}\n")

    metrics = {
        "actor/told_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/sft_loss": Metric(value=l_sft, aggregation=AggregationType.MEAN),
        "actor/bt_loss": Metric(value=l_bt, aggregation=AggregationType.MEAN),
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


LOSS_REGISTRY = {
    "told_sft_bt": told_sft_bt_loss,
    "igd_distill": None,  # registered below after import
}


def get_loss_fn(loss_type: str):
    if loss_type == "igd_distill":
        from .gad_losses import igd_distill_loss

        return igd_distill_loss
    if loss_type not in LOSS_REGISTRY or LOSS_REGISTRY[loss_type] is None:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Choose from: told_sft_bt, igd_distill")
    return LOSS_REGISTRY[loss_type]
