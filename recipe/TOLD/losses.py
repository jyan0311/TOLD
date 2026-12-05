"""TOLD loss: L_total = L_SFT + L_BT with STN negative-token sampling.

Used for both chat and reasoning. Config knobs live under ``algorithm``:

- ``spin_beta`` / ``dpo_beta``: BT temperature (chat tables often 5.0; reasoning often 0.1)
- ``lambda_sft`` / ``lambda_bt``: optional weights (default 1.0)
- ``delta_clip`` / ``pearson_clip``: clip on log-ratio advantages
- ``spin_loss_type``: ``sigmoid`` | ``hinge``

``get_loss_fn`` accepts: ``told_sft_bt``, ``told``, ``seqkd``, ``gad``, ``igd_distill``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding


def _algo_cfg(config):
    return config.algorithm if hasattr(config, "algorithm") else config.get("algorithm", {})


def told_sft_bt_loss(config, model_output, data: TensorDict, dp_group=None):
    """SFT on teacher tokens + token-level Bradley–Terry contrast (STN).

    L_SFT = -E[log π_θ(y_T)]
    L_BT  = -E[log σ(β(δ_w - δ_l))],  δ = clip(log π_θ - log π_ref, ±C)
    L_total = λ_SFT · L_SFT + λ_BT · L_BT
    """
    algo = _algo_cfg(config)
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 5.0)))
    lambda_sft = float(algo.get("lambda_sft", 1.0))
    lambda_bt = float(algo.get("lambda_bt", 1.0))
    delta_clip = float(
        algo.get("delta_clip", algo.get("pearson_clip", algo.get("igd_pearson_clip", 3.0)))
    )
    loss_type = algo.get("spin_loss_type", "sigmoid")

    actor_w = no_padding_2_padding(model_output["log_probs"], data)
    if "log_probs_neg" not in model_output:
        raise KeyError(
            "told_sft_bt_loss requires model_output['log_probs_neg'] "
            "(actor logp on STN-sampled negative tokens)."
        )
    actor_l = no_padding_2_padding(model_output["log_probs_neg"], data)

    pad_keys = [
        "response_mask",
        "is_real",
        "reference_log_probs_token",
        "reference_log_probs_token_neg",
    ]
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

    if not getattr(told_sft_bt_loss, "_debug_printed", False):
        told_sft_bt_loss._debug_printed = True
        print(f"\n{'=' * 60}")
        print("[DEBUG told_sft_bt_loss] First invocation")
        print(f"  beta={beta}  delta_clip=±{delta_clip}  λ_sft={lambda_sft}  λ_bt={lambda_bt}")
        print(f"  L_SFT={l_sft.item():.6f}  L_BT={l_bt.item():.6f}  loss={loss.item():.6f}")
        print(f"{'=' * 60}\n")

    metrics = {
        "actor/told_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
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


# Backward-compatible alias used by older reasoning scripts/docs.
seqkd_stn_bt_loss = told_sft_bt_loss


def get_loss_fn(loss_name: str = "told_sft_bt"):
    """Resolve loss callable.

    Accepts both chat-style names (``told_sft_bt``, ``igd_distill``) and
    reasoning-style names (``told``, ``seqkd``, ``gad``).
    """
    name = (loss_name or "told_sft_bt").lower()
    if name in ("gad", "igd_distill"):
        from .gad_losses import igd_distill_loss

        return igd_distill_loss
    if name in ("told_sft_bt", "told", "seqkd", "seqkd_stn_bt"):
        return told_sft_bt_loss
    raise ValueError(
        f"Unknown loss '{loss_name}'. Choose from: told_sft_bt, told, seqkd, gad, igd_distill"
    )


def resolve_loss_name(algo_cfg) -> str:
    """Pick loss name from Hydra ``algorithm`` block (chat or reasoning keys)."""
    if algo_cfg is None:
        return "told_sft_bt"
    get = algo_cfg.get if hasattr(algo_cfg, "get") else lambda k, d=None: d
    return str(get("loss_type", None) or get("loss_mode", None) or "told_sft_bt")


def resolve_stn_mode(algo_cfg) -> bool:
    """Whether to use the STN fast path (no student rollout).

    Prefer explicit ``training_mode``; otherwise infer from the loss name.
    """
    if algo_cfg is None:
        return True
    get = algo_cfg.get if hasattr(algo_cfg, "get") else lambda k, d=None: d
    training_mode = get("training_mode", None)
    if training_mode is not None:
        return str(training_mode).lower() == "stn"
    name = resolve_loss_name(algo_cfg).lower()
    return name in ("told_sft_bt", "told", "seqkd", "seqkd_stn_bt")
