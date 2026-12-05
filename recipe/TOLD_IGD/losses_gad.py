"""GAD (online IGD-distill) loss — extracted for TOLD_IGD suite."""

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding

def _extract_seq_logps(model_output, data):
    """Convert token-level log-probs to length-normalized sequence log-probs.

    Returns:
        log_prob:   [B, max_response_len] padded token log-probs
        loss_mask:  [B, max_response_len] float mask
        seq_logps:  [B] length-normalized sequence log-probs
        token_counts: [B] number of valid response tokens
    """
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    batch = data.select("labels", "is_real", "response_mask").to_padded_tensor()

    loss_mask = batch["response_mask"].to(log_prob.dtype)
    token_counts = loss_mask.sum(dim=-1).clamp(min=1)
    seq_logps = (log_prob * loss_mask).sum(dim=-1) / token_counts

    return log_prob, loss_mask, seq_logps, token_counts, batch


def _split_real_gen(seq_logps, batch):
    """Split sequence log-probs into real (chosen) and generated (rejected)."""
    is_real = batch["is_real"].to(torch.bool)
    real_logps = seq_logps[is_real]
    gen_logps = seq_logps[~is_real]

    pair_count = min(real_logps.shape[0], gen_logps.shape[0])
    return real_logps[:pair_count], gen_logps[:pair_count], pair_count


def _get_algo_params(config):
    """Extract algorithm parameters from config."""
    algo = config.algorithm if hasattr(config, "algorithm") else config.get("algorithm", {})
    beta = algo.get("spin_beta", algo.get("dpo_beta", 0.1))
    sft_weight = algo.get("aspd_sft_weight", 1.0)       # α for SFT in sft_dpo
    dpo_weight = algo.get("aspd_dpo_weight", 1.0)        # weight for DPO in sft_dpo
    orpo_beta = algo.get("aspd_orpo_beta", 0.1)          # β for ORPO
    loss_type = algo.get("spin_loss_type", "sigmoid")
    return beta, sft_weight, dpo_weight, orpo_beta, loss_type


# ---------------------------------------------------------------------------
# Loss 1: Pure SFT
# ---------------------------------------------------------------------------

def sft_loss(config, model_output, data: TensorDict, dp_group=None):
    """Pure SFT NLL loss on chosen (is_real=True) sequences only."""
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(model_output, data)
    is_real = batch["is_real"].to(torch.bool)

    # Token-level NLL only on real (chosen) sequences
    real_mask = is_real.unsqueeze(-1).expand_as(loss_mask)  # [B, resp_len]
    sft_mask = loss_mask * real_mask.float()
    total_tokens = sft_mask.sum().clamp(min=1)

    # NLL = -log_prob averaged over valid chosen tokens
    loss = -(log_prob * sft_mask).sum() / total_tokens

    real_logps = seq_logps[is_real]
    gen_logps = seq_logps[~is_real] if (~is_real).any() else torch.zeros(1, device=loss.device)

    metrics = {
        "actor/sft_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=real_logps.mean() if real_logps.numel() > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=gen_logps.mean() if gen_logps.numel() > 0 else loss * 0, aggregation=AggregationType.MEAN),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Loss 2: SPIN DPO
# ---------------------------------------------------------------------------

def spin_dpo_loss(config, model_output, data: TensorDict, dp_group=None):
    """Original SPIN loss: L = -log σ(β * [(π_w - π_l) - (ref_w - ref_l)])."""
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(model_output, data)
    real_logps, gen_logps, pair_count = _split_real_gen(seq_logps, batch)

    if pair_count == 0:
        zero = seq_logps.sum() * 0.0
        return zero, {"actor/spin_loss": Metric(value=zero, aggregation=AggregationType.MEAN)}

    # Reference log-probs
    ref_batch = data.select("reference_logps", "is_real").to_padded_tensor()
    ref_logps_all = ref_batch["reference_logps"]
    is_real = ref_batch["is_real"].to(torch.bool)
    ref_real = ref_logps_all[is_real][:pair_count]
    ref_gen = ref_logps_all[~is_real][:pair_count]

    beta, _, _, _, loss_type = _get_algo_params(config)

    pi_logratios = real_logps - gen_logps
    ref_logratios = ref_real - ref_gen
    logits = pi_logratios - ref_logratios

    if loss_type == "sigmoid":
        losses = -F.logsigmoid(beta * logits)
    elif loss_type == "hinge":
        losses = torch.relu(1 - beta * logits)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    loss = losses.mean()

    real_rewards = beta * (real_logps - ref_real).detach()
    gen_rewards = beta * (gen_logps - ref_gen).detach()

    metrics = {
        "actor/spin_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/spin_logits": Metric(value=logits.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=real_logps.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=gen_logps.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_real_logps": Metric(value=ref_real.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_gen_logps": Metric(value=ref_gen.mean(), aggregation=AggregationType.MEAN),
        "actor/real_rewards": Metric(value=real_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/gen_rewards": Metric(value=gen_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/reward_accuracies": Metric(value=(real_rewards > gen_rewards).float().mean(), aggregation=AggregationType.MEAN),
        "actor/reward_margins": Metric(value=(real_rewards - gen_rewards).mean(), aggregation=AggregationType.MEAN),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Loss 3: SFT + DPO combined
# ---------------------------------------------------------------------------

def sft_dpo_loss(config, model_output, data: TensorDict, dp_group=None):
    """Combined loss: α·SFT(y_w) + dpo_weight·DPO(y_w, y_l).

    SFT component trains the model to produce chosen tokens.
    DPO component pushes chosen above rejected relative to reference.
    """
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(model_output, data)
    is_real = batch["is_real"].to(torch.bool)
    real_logps, gen_logps, pair_count = _split_real_gen(seq_logps, batch)

    beta, sft_weight, dpo_weight, _, loss_type = _get_algo_params(config)

    # --- SFT component ---
    real_mask = is_real.unsqueeze(-1).expand_as(loss_mask)
    sft_mask = loss_mask * real_mask.float()
    total_tokens = sft_mask.sum().clamp(min=1)
    l_sft = -(log_prob * sft_mask).sum() / total_tokens

    # --- DPO component ---
    if pair_count > 0:
        ref_batch = data.select("reference_logps", "is_real").to_padded_tensor()
        ref_logps_all = ref_batch["reference_logps"]
        is_real_ref = ref_batch["is_real"].to(torch.bool)
        ref_real = ref_logps_all[is_real_ref][:pair_count]
        ref_gen = ref_logps_all[~is_real_ref][:pair_count]

        pi_logratios = real_logps - gen_logps
        ref_logratios = ref_real - ref_gen
        logits = pi_logratios - ref_logratios

        if loss_type == "sigmoid":
            l_dpo = (-F.logsigmoid(beta * logits)).mean()
        else:
            l_dpo = torch.relu(1 - beta * logits).mean()

        real_rewards = beta * (real_logps - ref_real).detach()
        gen_rewards = beta * (gen_logps - ref_gen).detach()
    else:
        l_dpo = l_sft * 0.0
        logits = torch.zeros(1, device=l_sft.device)
        real_rewards = torch.zeros(1, device=l_sft.device)
        gen_rewards = torch.zeros(1, device=l_sft.device)

    loss = sft_weight * l_sft + dpo_weight * l_dpo

    metrics = {
        "actor/total_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/sft_loss": Metric(value=l_sft, aggregation=AggregationType.MEAN),
        "actor/dpo_loss": Metric(value=l_dpo, aggregation=AggregationType.MEAN),
        "actor/spin_logits": Metric(value=logits.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=real_logps.mean() if pair_count > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=gen_logps.mean() if pair_count > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/reward_accuracies": Metric(value=(real_rewards > gen_rewards).float().mean(), aggregation=AggregationType.MEAN),
        "actor/reward_margins": Metric(value=(real_rewards - gen_rewards).mean(), aggregation=AggregationType.MEAN),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Loss 4: ORPO (Odds Ratio Preference Optimization)
# ---------------------------------------------------------------------------

def orpo_loss(config, model_output, data: TensorDict, dp_group=None):
    """ORPO loss: L = L_MLE(y_w) + β · L_OR(y_w, y_l).

    No reference model needed.  The odds-ratio penalty contrasts chosen vs
    rejected using the current policy alone.

    L_OR = -log σ(log(odds(y_w|x) / odds(y_l|x)))
    odds(y|x) = P(y|x) / (1 - P(y|x))

    Since P(y|x) = exp(avg_log_prob), we compute in log-space for stability.
    """
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(model_output, data)
    is_real = batch["is_real"].to(torch.bool)
    real_logps, gen_logps, pair_count = _split_real_gen(seq_logps, batch)

    _, _, _, orpo_beta, _ = _get_algo_params(config)

    # --- MLE component (SFT on chosen) ---
    real_mask = is_real.unsqueeze(-1).expand_as(loss_mask)
    sft_mask = loss_mask * real_mask.float()
    total_tokens = sft_mask.sum().clamp(min=1)
    l_mle = -(log_prob * sft_mask).sum() / total_tokens

    # --- Odds Ratio component ---
    if pair_count > 0:
        # log_odds = log(P/(1-P)) = log_P - log(1 - P)
        # For numerical stability with very small P:
        #   log(1-P) ≈ log(1 - exp(log_P))
        #   Use torch.log1p(-exp(log_P)) which is numerically stable
        def log_odds(logps):
            # logps are length-normalized avg log-probs (negative values)
            # Clamp to prevent log(0) issues
            logps_clamped = logps.clamp(max=-1e-4)
            log_1_minus_p = torch.log1p(-torch.exp(logps_clamped))
            return logps_clamped - log_1_minus_p

        real_log_odds = log_odds(real_logps)
        gen_log_odds = log_odds(gen_logps)
        log_odds_ratio = real_log_odds - gen_log_odds

        l_or = (-F.logsigmoid(log_odds_ratio)).mean()
    else:
        l_or = l_mle * 0.0
        log_odds_ratio = torch.zeros(1, device=l_mle.device)

    loss = l_mle + orpo_beta * l_or

    metrics = {
        "actor/total_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/mle_loss": Metric(value=l_mle, aggregation=AggregationType.MEAN),
        "actor/or_loss": Metric(value=l_or, aggregation=AggregationType.MEAN),
        "actor/log_odds_ratio": Metric(value=log_odds_ratio.mean() if pair_count > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=real_logps.mean() if pair_count > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=gen_logps.mean() if pair_count > 0 else loss * 0, aggregation=AggregationType.MEAN),
        "actor/or_accuracy": Metric(
            value=(real_logps > gen_logps).float().mean() if pair_count > 0 else loss * 0 + 0.5,
            aggregation=AggregationType.MEAN,
        ),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Loss 5: Unified Prefix-Guided Distillation
# ---------------------------------------------------------------------------
# Reference: "Implicit Reward as the Bridge: A Unified View of SFT and DPO"
#
# For each training pair (x, y_w, y_l):
#   1. Sample a split point k_i ~ U[ratio_min * T, ratio_max * T] over the
#      valid response tokens of y_w.
#   2. Prefix loss (anchoring): pure SFT NLL on y_w[<k_i].
#   3. Suffix loss (implicit-reward bridged):
#        r_real = beta * (logp_pi(y_w[>=k_i]) - logp_ref(y_w[>=k_i]))
#        r_gen  = beta * (logp_pi(y_l)        - logp_ref(y_l))
#        r_hat  = r_real - r_gen      (detached, for weight only)
#        w      = sigmoid(r_hat / tau)
#        L_sft  = -mean log_pi(y_w[>=k_i])
#        L_dpo  = -log_sigmoid(beta * (r_real - r_gen))
#        L_suffix = w * L_sft + (1 - w) * L_dpo
#   4. Total: L = L_prefix + L_suffix (mean over batch).
#
# IMPLEMENTATION NOTE — pragmatic approximation:
#   The trainer currently passes only a length-normalized SCALAR reference
#   logp per sequence, not per-token. We therefore approximate the per-token
#   ref logp as uniform across positions (i.e. ref_real_suffix_norm ≈
#   ref_real_full_norm). This is exact when the ref distribution is flat in
#   token space and a reasonable approximation otherwise. For a fully
#   faithful version, modify spin_trainer to also pack ref_token_logps.
# ---------------------------------------------------------------------------

def unified_prefix_loss(config, model_output, data: TensorDict, dp_group=None):
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(model_output, data)
    is_real = batch["is_real"].to(torch.bool)

    algo = config.algorithm if hasattr(config, "algorithm") else config.get("algorithm", {})
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 0.1)))
    tau = float(algo.get("unified_tau", 1.0))
    ratio_min = float(algo.get("unified_ratio_min", 0.2))
    ratio_max = float(algo.get("unified_ratio_max", 0.8))
    loss_type = algo.get("spin_loss_type", "sigmoid")
    prefix_weight = float(algo.get("unified_prefix_weight", 1.0))
    suffix_weight = float(algo.get("unified_suffix_weight", 1.0))

    # Reference (sequence-level, length-normalized scalar per sample).
    ref_batch = data.select("reference_logps", "is_real").to_padded_tensor()
    ref_logps_all = ref_batch["reference_logps"]      # [B] length-normalized
    is_real_ref = ref_batch["is_real"].to(torch.bool)

    # Pair real (y_w) with gen (y_l).
    real_idx = is_real.nonzero(as_tuple=True)[0]
    gen_idx = (~is_real).nonzero(as_tuple=True)[0]
    pair_count = min(real_idx.numel(), gen_idx.numel())
    if pair_count == 0:
        zero = seq_logps.sum() * 0.0
        return zero, {"actor/unified_loss": Metric(value=zero, aggregation=AggregationType.MEAN)}

    real_idx = real_idx[:pair_count]
    gen_idx = gen_idx[:pair_count]

    # --- Build per-token prefix/suffix masks for the y_w (real) rows ---
    # T_valid_i = number of valid response tokens for y_w_i
    real_loss_mask = loss_mask[real_idx]                  # [P, T_resp]
    T_valid = real_loss_mask.sum(dim=-1)                  # [P]
    # Random split ratio per sample
    rng = torch.rand(pair_count, device=loss_mask.device,
                     dtype=loss_mask.dtype) * (ratio_max - ratio_min) + ratio_min
    k = (rng * T_valid).clamp(min=1.0).round().to(torch.long)        # [P]
    # Use cumulative count of valid tokens to label each position 1..T_valid
    cumsum = real_loss_mask.cumsum(dim=-1)                            # [P, T_resp]
    prefix_mask = real_loss_mask * (cumsum <= k.unsqueeze(-1)).to(real_loss_mask.dtype)
    suffix_mask = real_loss_mask * (cumsum > k.unsqueeze(-1)).to(real_loss_mask.dtype)

    # --- Prefix SFT loss on y_w[<k] ---
    real_log_prob = log_prob[real_idx]                                # [P, T_resp]
    n_prefix = prefix_mask.sum(dim=-1).clamp(min=1.0)
    n_suffix = suffix_mask.sum(dim=-1).clamp(min=1.0)
    L_prefix_per = -(real_log_prob * prefix_mask).sum(dim=-1) / n_prefix    # [P]
    L_prefix = L_prefix_per.mean()

    # --- Suffix policy log-probs (length-normalized over suffix tokens) ---
    suf_pi_real = (real_log_prob * suffix_mask).sum(dim=-1) / n_suffix      # [P]
    # Whole y_l (already length-normalized per-token via seq_logps)
    pi_gen = seq_logps[gen_idx]                                             # [P]

    # --- Reference logps (approximation: per-token uniform over response) ---
    # ref_logps_all[i] is already length-normalized -> per-token avg.
    ref_real_full = ref_logps_all[real_idx]
    ref_gen = ref_logps_all[gen_idx]
    suf_ref_real = ref_real_full   # APPROX: assume uniform across tokens

    # --- Implicit reward gap (used for weight; detach to stop grad flow) ---
    r_real = beta * (suf_pi_real - suf_ref_real)
    r_gen = beta * (pi_gen - ref_gen)
    r_hat = (r_real - r_gen).detach()
    w = torch.sigmoid(r_hat / max(tau, 1e-6))                              # [P]

    # --- Suffix SFT (NLL on y_w suffix) ---
    L_sft_suffix_per = -suf_pi_real                                        # [P]

    # --- Suffix DPO ---
    dpo_logits = (suf_pi_real - suf_ref_real) - (pi_gen - ref_gen)
    if loss_type == "sigmoid":
        L_dpo_per = -F.logsigmoid(beta * dpo_logits)
    elif loss_type == "hinge":
        L_dpo_per = torch.relu(1.0 - beta * dpo_logits)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    # --- Mix ---
    L_suffix_per = w * L_sft_suffix_per + (1.0 - w) * L_dpo_per
    L_suffix = L_suffix_per.mean()

    loss = prefix_weight * L_prefix + suffix_weight * L_suffix

    # Metrics
    real_rewards = r_real.detach()
    gen_rewards = r_gen.detach()

    if not getattr(unified_prefix_loss, "_debug_printed", False):
        unified_prefix_loss._debug_printed = True
        print(f"\n{'='*60}")
        print(f"[DEBUG unified_prefix_loss] First invocation")
        print(f"  pair_count          = {pair_count}")
        print(f"  beta={beta} tau={tau} loss_type={loss_type}")
        print(f"  ratio range         = [{ratio_min}, {ratio_max}]")
        print(f"  T_valid (y_w):      mean={T_valid.float().mean():.1f} "
              f"min={T_valid.min().item()} max={T_valid.max().item()}")
        print(f"  k (split):          mean={k.float().mean():.1f} "
              f"min={k.min().item()} max={k.max().item()}")
        print(f"  L_prefix:           {L_prefix.item():.6f}")
        print(f"  L_suffix:           {L_suffix.item():.6f}")
        print(f"  weight w (mean):    {w.mean().item():.4f}")
        print(f"  r_hat:              mean={r_hat.mean().item():.4f}")
        print(f"  total loss:         {loss.item():.6f}")
        print(f"{'='*60}\n")

    metrics = {
        "actor/unified_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/prefix_loss": Metric(value=L_prefix, aggregation=AggregationType.MEAN),
        "actor/suffix_loss": Metric(value=L_suffix, aggregation=AggregationType.MEAN),
        "actor/unified_w": Metric(value=w.mean(), aggregation=AggregationType.MEAN),
        "actor/r_hat": Metric(value=r_hat.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=suf_pi_real.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=pi_gen.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_real_logps": Metric(value=suf_ref_real.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_gen_logps": Metric(value=ref_gen.mean(), aggregation=AggregationType.MEAN),
        "actor/real_rewards": Metric(value=real_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/gen_rewards": Metric(value=gen_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/reward_accuracies": Metric(
            value=(real_rewards > gen_rewards).float().mean(),
            aggregation=AggregationType.MEAN,
        ),
        "actor/reward_margins": Metric(
            value=(real_rewards - gen_rewards).mean(),
            aggregation=AggregationType.MEAN,
        ),
        "actor/k_mean": Metric(value=k.float().mean(), aggregation=AggregationType.MEAN),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Loss 6: GAIL-Induced State-Action Occupancy Alignment Distillation
# ---------------------------------------------------------------------------
# Reference: Derived from GAIL occupancy measure matching theory.
#
# Key insight: Minimising JS(ρ_E(s,a) || ρ_π(s,a)) is decomposed by
# forcing sampling from the expert state distribution ρ_E(s) into:
#
#   (i)  State distribution matching:  KL(ρ_E(s) || ρ_π(s))
#        → Prefix SFT loss on y_w[<k]  (Eq. 2)
#
#   (ii) Conditional action matching:  JS(π_E(·|s) || π_θ(·|s))
#        → Suffix DPO loss via implicit reward & Bradley-Terry model (Eq. 6)
#
# For each training pair (x, y_w, y_l):
#   T = valid token count of y_w
#   k ~ U[ratio_min * T, ratio_max * T]       ← random split point
#
#   # Sub-objective (i): state distribution matching → Prefix SFT
#   L_prefix = -mean_t∈[1,k-1] log π_θ(y_w_t | y_w_{<t})
#
#   # Sub-objective (ii): conditional action matching → Suffix DPO
#   a+ = y_w[≥k]  (expert suffix, from teacher/ground-truth)
#   a- = y_l       (student rollout)
#   logits = [log π_θ(a+|s)/π_ref(a+|s)] - [log π_θ(a-|s)/π_ref(a-|s)]
#   L_suffix = -log σ(β · logits)
#
#   # Combined:
#   L = α · L_prefix + L_suffix
#
# IMPLEMENTATION NOTE — pragmatic approximations (same as unified_prefix):
#   1. reference_logps is a sequence-level length-normalized scalar (not
#      per-token). Suffix ref logp is approximated as the full-sequence avg.
#   2. y_l is rolled out from the full prompt x (not prefix-conditioned
#      from s_k). Prefix-conditioned rollout would require vLLM changes.
#   These approximations do not affect algorithmic correctness for V1.
# ---------------------------------------------------------------------------

def gail_distill_loss(config, model_output, data: TensorDict, dp_group=None):
    """GAIL-induced State-Action Occupancy Alignment Distillation.

    Decomposes occupancy measure matching into two theoretically grounded
    sub-objectives:
      1. Prefix SFT (state distribution matching):
         L_prefix = -mean log π_θ(y_w[<k])
      2. Suffix DPO (conditional action matching via Bradley-Terry):
         L_suffix = -log σ(β · [(π_w - ref_w) - (π_l - ref_l)])

    Total: L = α · L_prefix + L_suffix

    Args:
        config: OmegaConf config with algorithm.{spin_beta, gail_ratio_min,
                gail_ratio_max, gail_prefix_weight, spin_loss_type}
        model_output: dict with "log_probs" (token-level, no-padding format)
        data: TensorDict with labels, is_real, reference_logps, response_mask
        dp_group: optional data-parallel process group
    """
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(
        model_output, data
    )
    is_real = batch["is_real"].to(torch.bool)

    # ---- Hyperparameters ----
    algo = (
        config.algorithm
        if hasattr(config, "algorithm")
        else config.get("algorithm", {})
    )
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 0.1)))
    ratio_min = float(algo.get("gail_ratio_min", 0.2))
    ratio_max = float(algo.get("gail_ratio_max", 0.8))
    loss_type = algo.get("spin_loss_type", "sigmoid")
    prefix_weight = float(algo.get("gail_prefix_weight", 1.0))  # α

    # ---- Reference log-probs (sequence-level, length-normalized scalar) ----
    ref_batch = data.select("reference_logps", "is_real").to_padded_tensor()
    ref_logps_all = ref_batch["reference_logps"]  # [B]

    # ---- Pair real (y_w) with generated (y_l) ----
    real_idx = is_real.nonzero(as_tuple=True)[0]
    gen_idx = (~is_real).nonzero(as_tuple=True)[0]
    pair_count = min(real_idx.numel(), gen_idx.numel())
    if pair_count == 0:
        zero = seq_logps.sum() * 0.0
        return zero, {
            "actor/gail_loss": Metric(
                value=zero, aggregation=AggregationType.MEAN
            )
        }

    real_idx = real_idx[:pair_count]
    gen_idx = gen_idx[:pair_count]

    # ================================================================
    # Build per-token prefix / suffix masks for y_w (real) rows
    #
    # Three modes (driven by ratio_min / ratio_max):
    #   • sft_only   (ratio_min == ratio_max == 1.0):
    #       prefix = full teacher, no suffix → pure SFT, no DPO term.
    #   • spin_full  (ratio_min == ratio_max == 0.0):
    #       prefix = full teacher (SFT on all tokens), suffix = full teacher
    #       (DPO between full teacher and full student).
    #   • mixed      (otherwise):
    #       split at k → prefix-SFT + suffix-DPO (current behaviour).
    # ================================================================
    real_loss_mask = loss_mask[real_idx]  # [P, T_resp]
    T_valid = real_loss_mask.sum(dim=-1)  # [P]

    sft_only = (ratio_min == 1.0 and ratio_max == 1.0)
    spin_full = (ratio_min == 0.0 and ratio_max == 0.0)

    if spin_full:
        # 保持与 sft_dpo_loss 完全一致：同一归一化方式与权重来源。
        loss, metrics = sft_dpo_loss(config, model_output, data, dp_group)
        metrics["actor/gail_loss"] = Metric(value=loss, aggregation=AggregationType.MEAN)
        return loss, metrics

    if sft_only:
        prefix_mask = real_loss_mask
        suffix_mask = torch.zeros_like(real_loss_mask)
        k = T_valid.to(torch.long)
    elif spin_full:
        prefix_mask = real_loss_mask
        suffix_mask = real_loss_mask
        k = torch.zeros(pair_count, device=loss_mask.device, dtype=torch.long)
    else:
        # Random split ratio per sample: k_i ~ U[ratio_min, ratio_max] * T_i
        gail_prefix_k = data.get("gail_prefix_k", None)
        if gail_prefix_k is not None:
            k = gail_prefix_k.to(loss_mask.device).to(torch.long)[real_idx]
            max_k = (T_valid - 1).clamp(min=1.0).to(torch.long)
            k = torch.minimum(k, max_k)
        else:
            rng = (
                torch.rand(pair_count, device=loss_mask.device, dtype=loss_mask.dtype)
                * (ratio_max - ratio_min)
                + ratio_min
            )
            k = (rng * T_valid).clamp(min=1.0).round().to(torch.long)  # [P]

        cumsum = real_loss_mask.cumsum(dim=-1)  # [P, T_resp]
        prefix_mask = real_loss_mask * (cumsum <= k.unsqueeze(-1)).to(real_loss_mask.dtype)
        suffix_mask = real_loss_mask * (cumsum > k.unsqueeze(-1)).to(real_loss_mask.dtype)

    n_prefix = prefix_mask.sum(dim=-1).clamp(min=1.0)  # [P]
    n_suffix_raw = suffix_mask.sum(dim=-1)             # [P]
    has_suffix = bool((n_suffix_raw > 0).any().item())
    n_suffix = n_suffix_raw.clamp(min=1.0)             # [P]

    # ================================================================
    # Sub-objective (i): Prefix SFT — state distribution matching
    #   L_prefix = -mean log π_θ(y_w[<k])                     (Eq. 2)
    # ================================================================
    real_log_prob = log_prob[real_idx]  # [P, T_resp]
    L_prefix_per = -(real_log_prob * prefix_mask).sum(dim=-1) / n_prefix  # [P]
    L_prefix = L_prefix_per.mean()

    # ================================================================
    # Sub-objective (ii): Suffix DPO — conditional action matching
    #   logits = (π_w_suf - ref_w_suf) - (π_l - ref_l)
    #   L_suffix = -log σ(β · logits)                          (Eq. 6)
    #
    # Skipped entirely when sft_only=True (no suffix tokens).
    # ================================================================
    pi_gen_full = seq_logps[gen_idx]           # [P]
    ref_real = ref_logps_all[real_idx]         # [P]
    ref_gen_full = ref_logps_all[gen_idx]      # [P]
    gen_log_prob = log_prob[gen_idx]           # [P, T_resp]
    gen_loss_mask = loss_mask[gen_idx]         # [P, T_resp]
    T_valid_gen = gen_loss_mask.sum(dim=-1)    # [P]

    if has_suffix:
        # Suffix policy log-probs for y_w (length-normalized over suffix tokens)
        suf_pi_real = (real_log_prob * suffix_mask).sum(dim=-1) / n_suffix  # [P]

        # Suffix reference log-probs for y_w: re-normalize over suffix tokens
        # only.  Previously used full-response ref (APPROX) which caused
        # normalization mismatch with suf_pi_real.
        ref_tok = data.get("reference_log_probs_token", None)
        if ref_tok is not None:
            # reference_log_probs_token is already in padded [B, max_resp_len]
            # format (left_right_2_no_padding does not convert it to nested).
            # Convert to padded tensor if it's nested (safety).
            if ref_tok.is_nested:
                ref_log_prob = no_padding_2_padding(ref_tok, data)
            else:
                ref_log_prob = ref_tok
            ref_log_prob_real = ref_log_prob[real_idx]  # [P, T_resp]
            suf_ref_real = (ref_log_prob_real * suffix_mask).sum(dim=-1) / n_suffix  # [P]
        else:
            # Fallback: token-uniform approximation over suffix only.
            # ref_real is length-norm over FULL response; rescale to suffix.
            # suf_ref_real ≈ ref_real * (T_valid / n_suffix) is wrong because
            # ref_real = sum_all / T_valid, and we want sum_suffix / n_suffix.
            # If we assume uniform per-token logp, sum_suffix ≈ ref_real * n_suffix,
            # so suf_ref_real = ref_real * n_suffix / n_suffix = ref_real.
            # But this is still an approximation; the correct fix is to provide
            # token-level ref logps.
            suf_ref_real = ref_real

        # Gen suffix log-probs: take the last n_suffix valid tokens for symmetry.
        gen_cumsum = gen_loss_mask.cumsum(dim=-1)
        gen_suffix_mask = gen_loss_mask * (
            gen_cumsum > (T_valid_gen - n_suffix).unsqueeze(-1)
        ).to(gen_loss_mask.dtype)
        n_suffix_gen = gen_suffix_mask.sum(dim=-1).clamp(min=1.0)
        pi_gen = (gen_log_prob * gen_suffix_mask).sum(dim=-1) / n_suffix_gen

        if ref_tok is not None:
            ref_log_prob_gen = ref_log_prob[gen_idx]  # [P, T_resp]
            suf_ref_gen = (ref_log_prob_gen * gen_suffix_mask).sum(dim=-1) / n_suffix_gen
        else:
            suf_ref_gen = ref_gen_full

        dpo_logits = (suf_pi_real - suf_ref_real) - (pi_gen - suf_ref_gen)

        if loss_type == "sigmoid":
            L_suffix_per = -F.logsigmoid(beta * dpo_logits)
        elif loss_type == "hinge":
            L_suffix_per = torch.relu(1.0 - beta * dpo_logits)
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

        L_suffix = L_suffix_per.mean()
        loss = prefix_weight * L_prefix + L_suffix
    else:
        # Pure SFT mode: keep gen-side tensors in graph as zero contribution
        # so distributed gradient sync stays well-defined.
        suf_pi_real = torch.zeros_like(L_prefix)
        suf_ref_real = ref_real
        pi_gen = torch.zeros_like(L_prefix)
        suf_ref_gen = ref_gen_full
        dpo_logits = torch.zeros_like(L_prefix)
        L_suffix = pi_gen.sum() * 0.0
        loss = prefix_weight * L_prefix + L_suffix

    # ================================================================
    # Metrics
    # ================================================================
    # Implicit rewards for monitoring: r(s,a) = β · log(π/π_ref)
    real_rewards = (beta * (suf_pi_real - suf_ref_real)).detach()
    gen_rewards = (beta * (pi_gen - suf_ref_gen)).detach()

    # First-invocation debug block
    if not getattr(gail_distill_loss, "_debug_printed", False):
        gail_distill_loss._debug_printed = True
        print(f"\n{'='*60}")
        print(f"[DEBUG gail_distill_loss] First invocation")
        print(f"  pair_count          = {pair_count}")
        print(f"  beta={beta}  loss_type={loss_type}  prefix_weight(α)={prefix_weight}")
        print(f"  ratio range         = [{ratio_min}, {ratio_max}]")
        print(
            f"  T_valid (y_w):      mean={T_valid.float().mean():.1f} "
            f"min={T_valid.min().item()} max={T_valid.max().item()}"
        )
        print(
            f"  k (split):          mean={k.float().mean():.1f} "
            f"min={k.min().item()} max={k.max().item()}"
        )
        print(
            f"  n_prefix (avg):     {n_prefix.mean():.1f}   "
            f"n_suffix (avg): {n_suffix.mean():.1f}"
        )
        print(f"  L_prefix:           {L_prefix.item():.6f}")
        print(f"  L_suffix (DPO):     {L_suffix.item():.6f}")
        print(f"  dpo_logits (mean):  {dpo_logits.mean().item():.4f}")
        print(f"  real_rewards:       {real_rewards.mean().item():.4f}")
        print(f"  gen_rewards:        {gen_rewards.mean().item():.4f}")
        print(f"  total loss:         {loss.item():.6f}")
        print(f"{'='*60}\n")

    metrics = {
        "actor/gail_loss": Metric(
            value=loss, aggregation=AggregationType.MEAN
        ),
        "actor/prefix_loss": Metric(
            value=L_prefix, aggregation=AggregationType.MEAN
        ),
        "actor/suffix_loss": Metric(
            value=L_suffix, aggregation=AggregationType.MEAN
        ),
        "actor/dpo_logits": Metric(
            value=dpo_logits.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/policy_real_logps": Metric(
            value=suf_pi_real.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/policy_gen_logps": Metric(
            value=pi_gen.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/ref_real_logps": Metric(
            value=suf_ref_real.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/ref_gen_logps": Metric(
            value=suf_ref_gen.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/real_rewards": Metric(
            value=real_rewards.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/gen_rewards": Metric(
            value=gen_rewards.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/reward_accuracies": Metric(
            value=(real_rewards > gen_rewards).float().mean(),
            aggregation=AggregationType.MEAN,
        ),
        "actor/reward_margins": Metric(
            value=(real_rewards - gen_rewards).mean(),
            aggregation=AggregationType.MEAN,
        ),
        "actor/k_mean": Metric(
            value=k.float().mean(), aggregation=AggregationType.MEAN
        ),
        "actor/prefix_token_count": Metric(
            value=n_prefix.mean(), aggregation=AggregationType.MEAN
        ),
        "actor/suffix_token_count": Metric(
            value=n_suffix.mean(), aggregation=AggregationType.MEAN
        ),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# IGD: Implicit-discriminator Generative Distillation
#
# Core idea (see NOTES/IGAD算法设计.md):
#   - GAD's optimal discriminator difference closes to DPO's implicit reward
#     difference => discriminator network evaporates.
#   - IGD = DPO/SPIN-style BT loss with teacher response y_T as chosen and
#     student rollout y_S as rejected, plus an optional Pearson-χ² anchor on
#     the chosen side to preserve KL trust-region (IRB Tab.3 row 2).
#
# Loss:
#   L_IGD = -log σ(β · (Δ_T - Δ_S))                         (BT / DPO core)
#   L_Pearson = E_{y_T}[ (1/4) z² - z ],  z = log π_θ(y_T) - log π_ref(y_T)
#   L_total = L_IGD + λ_P · L_Pearson
#
# Notes:
#   - Sequence-level length-normalised log-probs are used (consistent with
#     SPIN trainer's _compute_ref_seq_logps).
#   - ΔV term from IRB Lemma 1 is dropped (treated as 0); see §4.3 of design
#     doc for justification (V cancels in BT differences and is approximated
#     to 0 for the chosen anchor).
#   - On-policy student rollout (y_S) is produced by the SPIN trainer's
#     online rollout, exactly as in gail_distill. To run with offline student
#     samples, pre-generate y_S with a checkpoint and feed it through the
#     trainer's data pipeline (future work / manual workflow).
# ---------------------------------------------------------------------------

def gad_distill_loss(config, model_output, data: TensorDict, dp_group=None):
    """IGD loss: implicit-discriminator generative distillation.

    L = -log σ(β·(Δ_T - Δ_S)) + λ_P · [(1/4) z_T² - z_T]
    where Δ_y = log π_θ(y|x) - log π_ref(y|x), z_T = Δ_T (chosen).
    """
    log_prob, loss_mask, seq_logps, token_counts, batch = _extract_seq_logps(
        model_output, data
    )
    is_real = batch["is_real"].to(torch.bool)
    real_logps, gen_logps, pair_count = _split_real_gen(seq_logps, batch)

    algo = (
        config.algorithm
        if hasattr(config, "algorithm")
        else config.get("algorithm", {})
    )
    beta = float(algo.get("spin_beta", algo.get("dpo_beta", 0.1)))
    lambda_p = float(algo.get("igd_lambda_pearson", 0.3))
    pearson_clip = float(algo.get("igd_pearson_clip", 5.0))
    loss_type = algo.get("spin_loss_type", "sigmoid")
    pearson_c = float(algo.get("igd_pearson_c", 0.5))
    # ---------------------------------------------------------------
    # Loss form (top-level switch). Three options:
    #
    # "alpha_div" (default, recommended) — adaptive α-divergence mix.
    #     The three asymmetric-loss components are recast as an α-divergence
    #     interpolation between mode-covering (forward KL ≡ SFT) and
    #     mode-seeking (reverse KL proxy):
    #
    #       L_fKL = −E[log π_θ(y_T)]                       # α → 1 limit
    #       L_BT  = −E[log σ(β(Δ_w − Δ_l))] + (c/2) E[Δ_w²]  # α = 0.5 peak
    #       L_rKL = E[max(0, Δ_l)²]                         # α → 0 limit
    #
    #       L = α · L_fKL + 4α(1−α) · L_BT + (1−α) · L_rKL
    #
    #     The mixing weights satisfy (w_fKL, w_BT, w_rKL) =
    #         (0, 0, 1) at α=0,  (0.5, 1, 0.5) at α=0.5,  (1, 0, 0) at α=1
    #     so the BT term is naturally amplified (×1) in the middle and
    #     vanishes at the corners, where the linear / loser-quadratic
    #     pieces respectively take over.
    #
    #     α is set every step from a fitness signal ρ:
    #       ρ = exp(E[log π_θ(y_T)]) ∈ (0, 1]   (per-token, length-norm.)
    #       α = 1 − ρ · (1 − α_min),   α_min default 0.1
    #     so a poorly-fitted student (small ρ) → α≈1 → mostly SFT, while a
    #     well-fitted student (large ρ) → α≈α_min → mostly reverse KL.
    #     Detached from the autograd graph: α weights do not back-prop.
    #
    # "asymmetric" — fixed-weight one-sided χ² trust region:
    #     L_BT_core + λ_P · [−E[z_w] + (c/2)·E[z_w² + max(0, z_l)²]]
    #
    # "chi2_irb"  — legacy IRB Tab.3 row 2: λ_P · E[¼ z_w² − z_w]. Winner
    #     only; in length-normalised log-prob regimes acts as a SFT-like
    #     linear push.
    #
    # Back-compat: if `igd_pearson_form` is set and `igd_loss_form` is not,
    # use `igd_pearson_form` as the form (covers `asymmetric` / `chi2_irb`).
    # ---------------------------------------------------------------
    igd_loss_form = algo.get("igd_loss_form", None)
    if igd_loss_form is None:
        legacy = algo.get("igd_pearson_form", None)
        igd_loss_form = legacy if legacy is not None else "alpha_div"
    # Normalise common aliases / typos so misconfigured shell scripts don't
    # crash mid-training. Canonical values: alpha_div / asymmetric / chi2_irb.
    _aliases = {
        "alpha_divergence": "alpha_div",
        "alphadiv":         "alpha_div",
        "alpha-div":        "alpha_div",
        "asym":             "asymmetric",
        "asymetric":        "asymmetric",   # common typo
        "chi2":             "chi2_irb",
        "irb":              "chi2_irb",
    }
    igd_loss_form = _aliases.get(str(igd_loss_form).lower(), str(igd_loss_form).lower())
    alpha_min = float(algo.get("igd_alpha_min", 0.1))

    if pair_count == 0:
        zero = seq_logps.sum() * 0.0
        return zero, {
            "actor/igd_loss": Metric(value=zero, aggregation=AggregationType.MEAN)
        }

    # Reference log-probs (sequence-level, length-normalised)
    ref_batch = data.select("reference_logps", "is_real").to_padded_tensor()
    ref_logps_all = ref_batch["reference_logps"]
    is_real_ref = ref_batch["is_real"].to(torch.bool)
    ref_real = ref_logps_all[is_real_ref][:pair_count]
    ref_gen = ref_logps_all[~is_real_ref][:pair_count]

    # ---- (a) IGD core: BT on Δ_T - Δ_S (SPIN/DPO form) ----
    delta_T = real_logps - ref_real          # [P]
    delta_S = gen_logps - ref_gen            # [P]
    igd_logits = delta_T - delta_S           # [P]

    if loss_type == "sigmoid":
        L_igd_per = -F.logsigmoid(beta * igd_logits)
    elif loss_type == "hinge":
        L_igd_per = torch.relu(1.0 - beta * igd_logits)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    L_igd = L_igd_per.mean()

    # ---- (b) Three loss components shared by all forms ----
    # Always compute these so we can log them for diagnosis regardless of
    # which form is active. Cheap (a few elementwise ops on [P]).
    z_w = delta_T.clamp(min=-pearson_clip, max=pearson_clip)
    z_l = delta_S.clamp(min=-pearson_clip, max=pearson_clip)
    z_l_pos = F.relu(z_l)
    # Self-consistency rKL trigger (used by alpha_div::L_rKL and exposed as
    # `actor/pearson_rkl_trigger_frac` for *all* forms as a diagnostic of
    # how often the student ranks its own rollout above the teacher).
    rkl_gap = z_l - z_w
    rkl_trigger_frac = (rkl_gap > 0).float().mean().detach()

    # Component 1 — winner linear pull (≡ NLL on teacher, up to a
    # θ-independent constant log π_ref(y_T)).
    L_pearson_lin = -z_w.mean()                                # = -E[z_w]
    # Component 2 — winner quadratic anchor.
    L_pearson_quad_w = 0.5 * pearson_c * z_w.pow(2).mean()     # = (c/2)·E[z_w²]
    # Component 3 — loser one-sided quadratic anchor (ReLU on Δ_S).
    L_pearson_quad_l = 0.5 * pearson_c * z_l_pos.pow(2).mean() # = (c/2)·E[max(0,z_l)²]

    # ---- (c) Form-specific composition ----
    # All three forms decompose into the same atomic pieces above; they
    # only differ in (i) which pieces are included and (ii) how they are
    # weighted. Defaults of the α-divergence form make this a strict
    # generalisation of "asymmetric" (which is itself a generalisation of
    # "chi2_irb" — see the doc-comment near `igd_loss_form` above).
    if igd_loss_form == "chi2_irb":
        # Legacy IRB Tab.3 row 2:  λ_P · E[¼ z_w² − z_w]
        # Re-express via the atomic pieces (winner-only, c=0.5):
        L_pearson = (0.25 * z_w.pow(2)).mean() + L_pearson_lin
        L_pearson_quad_w_used = (0.25 * z_w.pow(2)).mean()
        L_pearson_quad_l_used = torch.zeros_like(L_pearson_quad_w_used)
        L_pearson_lin_used = L_pearson_lin
        loss = L_igd + lambda_p * L_pearson
        # α-div diagnostics: report a degenerate α=NaN to signal "not used".
        alpha_val = torch.zeros((), device=loss.device, dtype=loss.dtype)
        rho_val = torch.zeros_like(alpha_val)
        w_fkl_val = torch.zeros_like(alpha_val)
        w_bt_val  = torch.zeros_like(alpha_val)
        w_rkl_val = torch.zeros_like(alpha_val)
        margin_factor_val = torch.ones_like(alpha_val)
        alpha_base_val = torch.zeros_like(alpha_val)

    elif igd_loss_form == "asymmetric":
        # Fixed-weight one-sided χ² trust region:
        #   L = L_BT_core + λ_P · [-E[z_w] + (c/2)·(E[z_w²] + E[max(0,z_l)²])]
        L_pearson = L_pearson_lin + L_pearson_quad_w + L_pearson_quad_l
        L_pearson_quad_w_used = L_pearson_quad_w
        L_pearson_quad_l_used = L_pearson_quad_l
        L_pearson_lin_used = L_pearson_lin
        loss = L_igd + lambda_p * L_pearson
        alpha_val = torch.zeros((), device=loss.device, dtype=loss.dtype)
        rho_val = torch.zeros_like(alpha_val)
        w_fkl_val = torch.zeros_like(alpha_val)
        w_bt_val  = torch.zeros_like(alpha_val)
        w_rkl_val = torch.zeros_like(alpha_val)
        margin_factor_val = torch.ones_like(alpha_val)
        alpha_base_val = torch.zeros_like(alpha_val)

    elif igd_loss_form == "alpha_div":
        # Adaptive α-divergence mix.
        #   L_fKL = -E[log π_θ(y_T)]                          (per-token, length-norm.)
        #   L_BT  = L_igd + (c/2)·E[Δ_w²]                     (Pearson-anchored BT)
        #   L_rKL = E[max(0, Δ_l − Δ_w)²]                     (self-consistency rKL)
        #
        # NOTE on L_rKL (P0, supersedes earlier `E[max(0, Δ_l)²]`):
        #   We use the student's *own* implicit-reward margin Δ_l − Δ_w as
        #   the trigger, not the absolute loser anchor Δ_l ≥ 0. Rationale:
        #   on length-normalised log-probs the loser is already pulled
        #   toward π_ref(y_S) ≈ π_θ(y_S) early in training, so Δ_l > 0
        #   trips constantly and the rKL term drowns the BT signal.
        #   The self-consistency form `max(0, Δ_l − Δ_w)` only fires when
        #   the student itself ranks its own rollout y_S above the teacher
        #   sample y_T — that is the unambiguous "mode hack" / off-support
        #   signal we want to suppress, and gives zero gradient as long as
        #   the BT margin is positive.
        L_fKL = -real_logps.mean()
        L_BT_alpha = L_igd + L_pearson_quad_w
        # Self-consistency rKL trigger (P0). rkl_gap = z_l − z_w is computed
        # once near the top of the function; we just square the ReLU here.
        L_rKL = F.relu(rkl_gap).pow(2).mean()

        # ---- α schedule (P2) ----
        # Base schedule: α = 1 − ρ·(1 − α_min),  ρ = exp(E[log π_θ(y_T)]).
        # Optional margin-feedback modifier (off by default,
        # igd_margin_target ≤ 0 disables it):
        #     α ← clip(α · clip(margin / margin_target, 0.5, 2), α_min, 1)
        # where margin := E[β·(Δ_w − Δ_l)]. The user-spec intent is that
        # whenever the BT margin is small the schedule does NOT push α all
        # the way to α_min (i.e. keep BT active a bit longer). With the
        # literal formula above this only happens for margin_target chosen
        # such that the typical margin sits below margin_target — see the
        # comment near IGD_MARGIN_TARGET in run_igd_group.sh for tuning.
        margin_target = float(algo.get("igd_margin_target", 0.0))
        with torch.no_grad():
            mean_real_lp = real_logps.mean()
            rho = mean_real_lp.exp().clamp(min=1e-8, max=1.0)
            alpha_base = (1.0 - rho * (1.0 - alpha_min)).clamp(min=alpha_min, max=1.0)
            if margin_target > 0.0:
                margin_now = (beta * (delta_T - delta_S)).mean()
                margin_factor = (margin_now / margin_target).clamp(min=0.5, max=2.0)
                alpha = (alpha_base * margin_factor).clamp(min=alpha_min, max=1.0)
            else:
                margin_factor = torch.ones((), device=alpha_base.device, dtype=alpha_base.dtype)
                alpha = alpha_base
            w_fkl = alpha
            w_bt = 4.0 * alpha * (1.0 - alpha)
            w_rkl = 1.0 - alpha

        loss = w_fkl * L_fKL + w_bt * L_BT_alpha + w_rkl * L_rKL

        # Pearson aggregate metric: keep the same definition as 'asymmetric'
        # so the dashboard panel is comparable across forms.
        L_pearson = L_pearson_lin + L_pearson_quad_w + L_pearson_quad_l
        L_pearson_quad_w_used = L_pearson_quad_w
        L_pearson_quad_l_used = L_pearson_quad_l
        L_pearson_lin_used = L_pearson_lin
        alpha_val = alpha.detach()
        rho_val = rho.detach()
        w_fkl_val = w_fkl.detach()
        w_bt_val = w_bt.detach()
        w_rkl_val = w_rkl.detach()
        margin_factor_val = margin_factor.detach()
        alpha_base_val = alpha_base.detach()
    else:
        raise ValueError(
            f"Unknown igd_loss_form: {igd_loss_form!r}; "
            f"expected one of 'alpha_div', 'asymmetric', 'chi2_irb'."
        )

    # ---- Metrics ----
    real_rewards = (beta * delta_T).detach()
    gen_rewards = (beta * delta_S).detach()

    if not getattr(gad_distill_loss, "_debug_printed", False):
        gad_distill_loss._debug_printed = True
        print(f"\n{'='*60}")
        print(f"[DEBUG gad_distill_loss] First invocation")
        print(f"  pair_count = {pair_count}")
        print(f"  beta = {beta}  lambda_P = {lambda_p}  pearson_clip = {pearson_clip}")
        print(f"  igd_loss_form = {igd_loss_form}  pearson_c = {pearson_c}  alpha_min = {alpha_min}")
        print(f"  delta_T (mean) = {delta_T.mean().item():.4f}")
        print(f"  delta_S (mean) = {delta_S.mean().item():.4f}")
        print(f"  igd_logits (mean) = {igd_logits.mean().item():.4f}")
        print(f"  L_igd            = {L_igd.item():.6f}")
        print(f"  L_pearson_lin    = {L_pearson_lin.item():.6f}  (-E[z_w])")
        print(f"  L_pearson_quad_w = {L_pearson_quad_w.item():.6f}")
        print(f"  L_pearson_quad_l = {L_pearson_quad_l.item():.6f}")
        print(f"  L_pearson(total) = {L_pearson.item():.6f}")
        if igd_loss_form == "alpha_div":
            print(f"  rho   = {rho_val.item():.4f}    alpha = {alpha_val.item():.4f}")
            print(f"  w_fkl = {w_fkl_val.item():.4f}  w_bt  = {w_bt_val.item():.4f}  w_rkl = {w_rkl_val.item():.4f}")
        print(f"  total            = {loss.item():.6f}")
        print(f"{'='*60}\n")

    metrics = {
        "actor/igd_loss": Metric(value=loss, aggregation=AggregationType.MEAN),
        "actor/igd_bt_loss": Metric(value=L_igd, aggregation=AggregationType.MEAN),
        "actor/igd_pearson_loss": Metric(value=L_pearson, aggregation=AggregationType.MEAN),
        "actor/igd_logits": Metric(value=igd_logits.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_real_logps": Metric(value=real_logps.mean(), aggregation=AggregationType.MEAN),
        "actor/policy_gen_logps": Metric(value=gen_logps.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_real_logps": Metric(value=ref_real.mean(), aggregation=AggregationType.MEAN),
        "actor/ref_gen_logps": Metric(value=ref_gen.mean(), aggregation=AggregationType.MEAN),
        "actor/real_rewards": Metric(value=real_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/gen_rewards": Metric(value=gen_rewards.mean(), aggregation=AggregationType.MEAN),
        "actor/reward_accuracies": Metric(
            value=(real_rewards > gen_rewards).float().mean(),
            aggregation=AggregationType.MEAN,
        ),
        "actor/reward_margins": Metric(
            value=(real_rewards - gen_rewards).mean(),
            aggregation=AggregationType.MEAN,
        ),
        # Winner z = Δ_T statistics (kept under legacy names for dashboard
        # continuity).
        "actor/pearson_z_mean":    Metric(value=z_w.mean(),       aggregation=AggregationType.MEAN),
        "actor/pearson_z_abs_max": Metric(value=z_w.abs().max(),  aggregation=AggregationType.MEAN),
        # Decomposition of L_pearson into linear / quadratic-winner /
        # quadratic-loser pieces. Lets us inspect which term dominates and
        # confirm the asymmetric form is doing what we expect (i.e. the
        # loser quadratic only fires when delta_S goes positive).
        "actor/pearson_lin":      Metric(value=L_pearson_lin,    aggregation=AggregationType.MEAN),
        "actor/pearson_quad":     Metric(value=L_pearson_quad_w, aggregation=AggregationType.MEAN),
        "actor/pearson_quad_w":   Metric(value=L_pearson_quad_w, aggregation=AggregationType.MEAN),
        "actor/pearson_quad_l":   Metric(value=L_pearson_quad_l, aggregation=AggregationType.MEAN),
        # Loser-side diagnostics: how often is the student over-preferring
        # its own rollout (Δ_S > 0)? When this stays near zero the loser
        # anchor contributes nothing — that is the desired regime.
        "actor/pearson_zl_mean":      Metric(value=z_l.mean(),                          aggregation=AggregationType.MEAN),
        "actor/pearson_zl_pos_frac":  Metric(value=(z_l > 0).float().mean(),            aggregation=AggregationType.MEAN),
        "actor/pearson_zl_pos_mean":  Metric(value=F.relu(z_l).mean(),                  aggregation=AggregationType.MEAN),
        # α-divergence diagnostics. Zero/degenerate when igd_loss_form !=
        # 'alpha_div', so still safe to plot in a unified dashboard.
        "actor/alpha_div_rho":            Metric(value=rho_val,          aggregation=AggregationType.MEAN),
        "actor/alpha_div_alpha":          Metric(value=alpha_val,        aggregation=AggregationType.MEAN),
        "actor/alpha_div_alpha_base":     Metric(value=alpha_base_val,   aggregation=AggregationType.MEAN),
        "actor/alpha_div_margin_factor":  Metric(value=margin_factor_val,aggregation=AggregationType.MEAN),
        "actor/alpha_div_w_fkl":          Metric(value=w_fkl_val,        aggregation=AggregationType.MEAN),
        "actor/alpha_div_w_bt":           Metric(value=w_bt_val,         aggregation=AggregationType.MEAN),
        "actor/alpha_div_w_rkl":          Metric(value=w_rkl_val,        aggregation=AggregationType.MEAN),
        # P1: how often does the student rank its own rollout above the
        # teacher? = E[1{Δ_l > Δ_w}]. Healthy regime: < 0.30. > 0.50 =
        # mode-hack territory; α-div schedule should be pushing α down.
        "actor/pearson_rkl_trigger_frac": Metric(value=rkl_trigger_frac, aggregation=AggregationType.MEAN),
    }
    return loss, metrics


