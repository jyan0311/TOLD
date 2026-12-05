"""GAD (IGD distill) loss for on-policy distillation with rollout."""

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

def igd_distill_loss(config, model_output, data: TensorDict, dp_group=None):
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

    if not getattr(igd_distill_loss, "_debug_printed", False):
        igd_distill_loss._debug_printed = True
        print(f"\n{'='*60}")
        print(f"[DEBUG igd_distill_loss] First invocation")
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

# Alias used by reasoning launchers (loss_mode=gad).
gad_distill_loss = igd_distill_loss
