"""Original SPIN algorithm implemented on the verl new architecture (TensorDict + AgentLoop).

Key difference from recipe/spin (Online DPO):
  - chosen  = SFT ground-truth response from the dataset  (always)
  - rejected = model-generated response                     (always)
  - No reward function needed for preference — the ground truth is always preferred.
  - SPIN loss: L = -log σ(β * [(π_real - π_gen) - (π_ref_real - π_ref_gen)])
"""

import json
import os
import signal
import subprocess
import time
import traceback
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pprint import pprint
from typing import Any, Optional

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm
from tensordict import TensorDict

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import ResourcePoolManager, create_colocated_worker_cls
from verl.trainer.ppo.metric_utils import compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.utils import Role, WorkerType, need_reference_policy
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import reduce_metrics
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils import tensordict_utils as tu
from verl.utils.torch_functional import masked_mean
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding
from verl.utils.attention_utils import pad_input
from verl.utils.tracking import Tracking, ValidationGenerationsLogger
from verl.utils.chat_template import apply_chat_template
from verl.utils.tokenizer import normalize_token_ids

from .dataset import TOLDDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _timer(name: str, timing_raw: dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last


def _compute_response_info(batch: DataProto) -> dict[str, Any]:
    """Compute prompt / response length stats from a DataProto batch."""
    try:
        prompt_len = batch.batch["prompts"].shape[1]
        resp_len = batch.batch["responses"].shape[1]
        bs = batch.batch.batch_size[0]
        if "response_mask" in batch.batch:
            resp_lens = batch.batch["response_mask"].sum(dim=1).float()
        else:
            resp_lens = torch.full((bs,), resp_len, dtype=torch.float32, device=batch.batch.device)
        prompt_lens = torch.full((bs,), prompt_len, dtype=torch.float32, device=batch.batch.device)
        return {
            "prompt_length": prompt_lens,
            "response_length": resp_lens,
            "max_response_length": resp_len,
            "max_prompt_length": prompt_len,
        }
    except KeyError:
        bs = batch.batch.batch_size[0] if batch.batch.batch_size else 1
        return {
            "prompt_length": torch.zeros(bs),
            "response_length": torch.zeros(bs),
            "max_response_length": 0,
            "max_prompt_length": 0,
        }


def compute_spin_metrics(batch: DataProto) -> dict[str, Any]:
    """Lightweight metric computation for SPIN (length stats only)."""
    metrics = {}
    info = _compute_response_info(batch)
    pl = info["prompt_length"]
    rl = info["response_length"]
    metrics.update({
        "response_length/mean": rl.mean().item(),
        "response_length/max": rl.max().item(),
        "response_length/min": rl.min().item(),
        "response_length/clip_ratio": (rl == info["max_response_length"]).float().mean().item(),
        "prompt_length/mean": pl.mean().item(),
        "prompt_length/max": pl.max().item(),
        "prompt_length/min": pl.min().item(),
        "prompt_length/clip_ratio": (pl == info["max_prompt_length"]).float().mean().item(),
    })
    return metrics


def _sanitize_metrics_for_logging(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert tensor/numpy scalar metrics to plain Python numbers for logging."""
    sanitized = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                sanitized[key] = value.detach().item()
            else:
                sanitized[key] = value.detach().mean().item()
        elif isinstance(value, np.generic):
            sanitized[key] = float(value)
        else:
            sanitized[key] = value
    return sanitized


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().item()
        return value.detach().float().mean().item()
    if isinstance(value, np.generic):
        return float(value)
    return value


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

class RayTOLDTrainer:
    """SPIN trainer on the new verl architecture (TensorDict + AgentLoop).

    Data flow (per step):
      1. Load prompt + ground_truth from TOLDDataset
      2. Generate model response via AgentLoopManager  (n=1 → rejected)
      3. Tokenize ground_truth → construct "real" sequences  (chosen)
      4. Pack real + generated together, compute ref log-probs
      5. Pack into TensorDict with is_real flag + reference_logps
      6. update_actor → forward pass computes policy log-probs → SPIN loss
    """

    def __init__(
        self,
        config,
        tokenizer,
        processor,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=None,
        val_reward_fn=None,
        device_name=None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Only hybrid engine is supported"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(config)
        self.use_rm = False  # SPIN never uses a reward model
        self.use_critic = False
        self.ray_worker_group_cls = ray_worker_group_cls
        self.validation_generations_logger = ValidationGenerationsLogger()
        self.async_rollout_mode = False
        self.device_name = device_name or self.config.trainer.device

        self._wall_time_sec_cum = 0.0
        self._async_eval_procs: list[subprocess.Popen] = []
        self._async_eval_seen_steps: set[int] = set()
        self._latest_async_eval_step: Optional[int] = None
        self._latest_async_eval_metrics: dict[str, Any] = {}
        self._metrics_dir = os.path.join(self.config.trainer.default_local_dir, "metrics")
        os.makedirs(self._metrics_dir, exist_ok=True)
        self._train_jsonl_path = os.path.join(self._metrics_dir, "train.jsonl")
        self._mech_jsonl_path = os.path.join(self._metrics_dir, "mech.jsonl")

        self._create_dataloader()

    def _metric_get(self, metrics: dict[str, Any], keys: list[str], default=None):
        for k in keys:
            if k in metrics and metrics[k] is not None:
                return _to_python_scalar(metrics[k])
        return default

    def _append_jsonl(self, path: str, row: dict[str, Any]):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _extract_async_eval_metrics(self, payload: dict[str, Any]) -> dict[str, Any]:
        metrics_obj = payload.get("metrics", payload)
        if not isinstance(metrics_obj, dict):
            return {}

        def _pick(*keys):
            for key in keys:
                if key in metrics_obj and metrics_obj[key] is not None:
                    return _to_python_scalar(metrics_obj[key])
            return None

        return {
            "mtbench_mini_1t": _pick("MT-1T", "mt_1t", "mtbench_mini_1t"),
            "mtbench_mini_2t": _pick("MT-2T", "mt_2t", "mtbench_mini_2t"),
            "arena_wr": _pick("Arena-WR", "arena_wr", "arena_win_rate"),
            "alpacaeval_mini_winrate": _pick("AlpacaEval-WR", "alpacaeval_win_rate", "alpacaeval_mini_winrate"),
            "repeat_ngram_rate": _pick("repeat_ngram_rate"),
            "eos_rate": _pick("eos_rate"),
        }

    def _refresh_async_eval_metrics(self):
        try:
            metric_files = [
                f for f in os.listdir(self._metrics_dir)
                if f.startswith("async_eval_step") and f.endswith(".json")
            ]
        except Exception:
            return

        if not metric_files:
            return

        newest_step = self._latest_async_eval_step
        newest_metrics = self._latest_async_eval_metrics

        for file_name in sorted(metric_files):
            step_str = file_name[len("async_eval_step"):-len(".json")]
            if not step_str.isdigit():
                continue
            step = int(step_str)
            if step in self._async_eval_seen_steps:
                continue

            path = os.path.join(self._metrics_dir, file_name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                continue

            parsed = self._extract_async_eval_metrics(payload)
            self._async_eval_seen_steps.add(step)

            if newest_step is None or step >= newest_step:
                newest_step = step
                newest_metrics = parsed

        self._latest_async_eval_step = newest_step
        self._latest_async_eval_metrics = newest_metrics

    def _write_train_jsonl(self, metrics: dict[str, Any], epoch: int, batch_idx: int):
        row = {
            "step": int(self.global_steps),
            "epoch": int(epoch),
            "batch_idx": int(batch_idx),
            "loss_total": self._metric_get(metrics, ["actor/igd_loss", "actor/gail_loss", "actor/loss"]),
            "loss_nll": self._metric_get(metrics, ["actor/igd_nll_loss", "actor/sft_loss", "actor/loss_nll"]),
            "loss_bt": self._metric_get(metrics, ["actor/igd_bt_loss", "actor/bt_loss"]),
            "lambda_nll": self._metric_get(metrics, ["actor/lambda_nll"], default=float(self.config.get("algorithm", {}).get("igd_lambda_nll", 0.0))),
            "lambda_igd": self._metric_get(metrics, ["actor/lambda_igd"], default=float("nan")),
            "grad_norm": self._metric_get(metrics, ["actor/grad_norm", "grad_norm"]),
            "lr": self._metric_get(metrics, ["actor/lr", "lr"]),
            "throughput": self._metric_get(metrics, ["perf/throughput"]),
            "time_per_step": self._metric_get(metrics, ["perf/time_per_step", "timing_s/step"]),
            "prompt_len_mean": self._metric_get(metrics, ["prompt_length/mean"]),
            "prompt_len_max": self._metric_get(metrics, ["prompt_length/max"]),
            "prompt_len_min": self._metric_get(metrics, ["prompt_length/min"]),
            "response_len_mean": self._metric_get(metrics, ["response_length/mean"]),
            "response_len_max": self._metric_get(metrics, ["response_length/max"]),
            "response_len_min": self._metric_get(metrics, ["response_length/min"]),
            "clip_rate_w": self._metric_get(metrics, ["actor/clip_rate_w"]),
            "clip_rate_l": self._metric_get(metrics, ["actor/clip_rate_l"]),
            "neg_eq_teacher_rate": self._metric_get(metrics, ["actor/neg_eq_teacher_rate"]),
            "kl_to_ref_schulman": self._metric_get(metrics, ["actor/kl_to_ref_schulman"]),
            "wall_time_sec_cum": self._metric_get(metrics, ["wall_time_sec_cum"]),
            "gpu_hours_cum": self._metric_get(metrics, ["gpu_hours_cum"]),
        }
        self._append_jsonl(self._train_jsonl_path, row)

    def _write_mech_jsonl(self, metrics: dict[str, Any]):
        mech_freq = int(self.config.trainer.get(
            "mech_save_freq",
            self.config.trainer.get("sample_save_freq", 50),
        ))
        if mech_freq <= 0:
            return
        if not (self.global_steps == 1 or self.global_steps % mech_freq == 0):
            return

        sigma_keys = sorted([k for k in metrics.keys() if k.startswith("actor/sigma_hist_bin_")])
        sigma_hist = [_to_python_scalar(metrics[k]) for k in sigma_keys]

        row = {
            "step": int(self.global_steps),
            "winner_logp": self._metric_get(metrics, ["actor/policy_real_logps"]),
            "train_entropy": self._metric_get(metrics, ["actor/entropy_train"]),
            "kl_to_ref": self._metric_get(metrics, ["actor/kl_to_ref_schulman"]),
            "delta_w_mean": self._metric_get(metrics, ["actor/delta_w_tok"]),
            "delta_l_mean": self._metric_get(metrics, ["actor/delta_l_tok"]),
            "sigma_mean": self._metric_get(metrics, ["actor/sigma_mean"]),
            "sigma_std": self._metric_get(metrics, ["actor/sigma_std"]),
            "sigma_hist": sigma_hist,
            "sigma_hist_bins": len(sigma_hist),
            "mini_eval_source_step": self._latest_async_eval_step,
            "mtbench_mini_1t": self._latest_async_eval_metrics.get("mtbench_mini_1t"),
            "mtbench_mini_2t": self._latest_async_eval_metrics.get("mtbench_mini_2t"),
            "arena_wr": self._latest_async_eval_metrics.get("arena_wr"),
            "alpacaeval_mini_winrate": self._latest_async_eval_metrics.get("alpacaeval_mini_winrate"),
            "repeat_ngram_rate": self._latest_async_eval_metrics.get("repeat_ngram_rate"),
            "eos_rate": self._latest_async_eval_metrics.get("eos_rate"),
        }
        self._append_jsonl(self._mech_jsonl_path, row)

        if sigma_hist:
            sigma_path = os.path.join(self._metrics_dir, f"sigma_step{self.global_steps:06d}.npy")
            np.save(sigma_path, np.asarray(sigma_hist, dtype=np.float32))

    def _maybe_trigger_async_eval(self):
        eval_cmd_tpl = self.config.trainer.get("async_eval_cmd", "")
        eval_freq = int(self.config.trainer.get("async_eval_freq", 400))
        if not eval_cmd_tpl or eval_freq <= 0:
            return
        if self.global_steps % eval_freq != 0:
            return

        ckpt_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        cmd = eval_cmd_tpl.format(
            step=self.global_steps,
            ckpt_dir=ckpt_dir,
            default_local_dir=self.config.trainer.default_local_dir,
        )
        try:
            proc = subprocess.Popen(["bash", "-lc", cmd], cwd=os.getcwd())
            self._async_eval_procs.append(proc)
            print(f"[async_eval] launched at step={self.global_steps}: {cmd}")
        except Exception as e:
            print(f"[async_eval] failed to launch: {e}")

    # ------------------------------------------------------------------
    # DataLoader
    # ------------------------------------------------------------------

    def _create_dataloader(self):
        from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

        train_dataset = TOLDDataset(
            data_files=self.config.data.train_files,
            tokenizer=self.tokenizer,
            config=self.config.data,
            processor=self.processor,
            max_samples=self.config.data.get("train_max_samples", -1),
        )
        val_dataset = TOLDDataset(
            data_files=self.config.data.val_files,
            tokenizer=self.tokenizer,
            config=self.config.data,
            processor=self.processor,
            max_samples=self.config.data.get("val_max_samples", -1),
        )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        self.train_dataloader = StatefulDataLoader(
            dataset=train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=default_collate_fn,
        )
        self.val_dataloader = StatefulDataLoader(
            dataset=val_dataset,
            batch_size=len(val_dataset),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=default_collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Val dataloader is empty!"

        total_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_steps
        print(f"[TOLD] Total training steps: {total_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_steps
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Worker init
    # ------------------------------------------------------------------

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        # Actor + Rollout
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout],
            config=self.config.actor_rollout_ref,
            role="actor_rollout",
        )
        self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls

        # Reference policy
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_cls

        # Spawn workers
        all_wg = {}
        self.wg_dicts = []
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            self.wg_dicts.append(wg_dict)

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # AgentLoopManager for async rollout
        from verl.experimental.agent_loop import AgentLoopManager
        from functools import partial

        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
        )
        self.async_rollout_mode = True

        # CheckpointEngineManager: handles FSDP → vLLM weight synchronization.
        # Without this, vLLM never receives the actor model weights and generates garbage.
        from verl.checkpoint_engine import CheckpointEngineManager
        from verl.utils.config import omega_conf_to_dataclass
        checkpoint_engine_config = omega_conf_to_dataclass(
            self.config.actor_rollout_ref.rollout.checkpoint_engine
        )
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.async_rollout_manager.rollout_replicas,
        )
        # Sleep replicas before initial weight sync (will be woken up by update_weights)
        self.checkpoint_manager.sleep_replicas()

        # Inject TOLD / GAD loss (chat: loss_type=told_sft_bt|igd_distill; reasoning: loss_mode=told|gad).
        algo_cfg = self.config.get("algorithm", {})
        from .losses import get_loss_fn, resolve_loss_name

        loss_name = resolve_loss_name(algo_cfg)
        loss_fn = partial(get_loss_fn(loss_name), config=self.config)
        print(f"[TOLD] Using loss: {loss_name}")
        self.actor_rollout_wg.set_loss_fn(loss_fn)

        # Compatibility shim
        self.actor_rollout_wg.update_actor_spin = self._update_actor_spin_proxy

    # ------------------------------------------------------------------
    # Ground-truth tokenization
    # ------------------------------------------------------------------

    def _tokenize_ground_truths(self, ground_truths: list[str], max_response_length: int):
        """Tokenize ground-truth response texts.

        Returns:
            gt_input_ids:      [B, max_response_length]  (padded with pad_token_id)
            gt_attention_mask: [B, max_response_length]  (1 for real tokens, 0 for pad)
        """
        pad_token_id = self.tokenizer.pad_token_id or 0
        eos_token_id = self.tokenizer.eos_token_id

        all_ids = []
        all_masks = []
        for gt_text in ground_truths:
            token_ids = self.tokenizer.encode(gt_text, add_special_tokens=False)
            token_ids.append(eos_token_id)
            # Truncate
            if len(token_ids) > max_response_length:
                token_ids = token_ids[:max_response_length]
            attn = [1] * len(token_ids)
            # Pad
            pad_len = max_response_length - len(token_ids)
            token_ids = token_ids + [pad_token_id] * pad_len
            attn = attn + [0] * pad_len
            all_ids.append(token_ids)
            all_masks.append(attn)

        gt_input_ids = torch.tensor(all_ids, dtype=torch.long)
        gt_attention_mask = torch.tensor(all_masks, dtype=torch.long)
        return gt_input_ids, gt_attention_mask

    def _build_prompt_ids(self, raw_prompt):
        """Tokenize raw prompt messages into prompt token ids."""
        if self.processor is not None:
            text = apply_chat_template(
                self.processor,
                raw_prompt,
                add_generation_prompt=True,
                tokenize=False,
                **self.config.data.get("apply_chat_template_kwargs", {}),
            )
            model_inputs = self.processor(
                text=[text],
                return_tensors="pt",
                do_sample_frames=False,
            )
            prompt_ids = normalize_token_ids(model_inputs.pop("input_ids"))
        else:
            tokenized_prompt = apply_chat_template(
                self.tokenizer,
                raw_prompt,
                add_generation_prompt=True,
                tokenize=True,
                **self.config.data.get("apply_chat_template_kwargs", {}),
            )
            prompt_ids = normalize_token_ids(tokenized_prompt)
        return prompt_ids

    def _prepare_gail_prefill(self, gen_batch: DataProto):
        """Compute split point k (and optional prefill ids) for GAIL.

        Boundary semantics:
          - ratio_min == ratio_max == 1.0 → k = T_valid (pure SFT, no DPO)
          - ratio_min == ratio_max == 0.0 → k = 0       (full SFT + full DPO)
          - else → sample k ~ U[ratio_min, ratio_max] * T_valid

        If gail_curriculum=True, the upper bound of the sampling window
        linearly decays from ratio_max → ratio_min over training, so the
        teacher prefix shrinks as training progresses.
        """
        algo_cfg = self.config.get("algorithm", {})
        if algo_cfg.get("loss_type", None) != "gail_distill":
            return None

        ratio_min = float(algo_cfg.get("gail_ratio_min", 0.2))
        ratio_max = float(algo_cfg.get("gail_ratio_max", 0.8))
        use_prefill = bool(algo_cfg.get("gail_use_prefill", False))
        use_curriculum = bool(algo_cfg.get("gail_curriculum", False))
        max_resp_len = self.config.data.max_response_length

        raw_prompts = list(gen_batch.non_tensor_batch.get("raw_prompt", []))
        if not raw_prompts:
            return None
        ground_truths = list(gen_batch.non_tensor_batch.get("ground_truth", [""] * len(raw_prompts)))

        gt_input_ids, gt_attention_mask = self._tokenize_ground_truths(ground_truths, max_resp_len)
        t_valid = gt_attention_mask.sum(dim=-1).to(torch.float32)

        # ---- Compute split point k according to the active mode ----
        if ratio_min == 1.0 and ratio_max == 1.0:
            # Pure SFT: full teacher as prefix, no suffix.
            k = t_valid.to(torch.long)
        elif ratio_min == 0.0 and ratio_max == 0.0:
            # Full SFT + full DPO: no teacher prefix.
            k = torch.zeros_like(t_valid, dtype=torch.long)
        else:
            if use_curriculum:
                total_steps = max(1, int(getattr(self, "total_training_steps", 1)))
                progress = min(1.0, max(0.0, (self.global_steps - 1) / total_steps))
                # Upper bound decays from ratio_max → ratio_min linearly.
                cur_hi = ratio_max + (ratio_min - ratio_max) * progress
                lo, hi = ratio_min, max(cur_hi, ratio_min)
            else:
                lo, hi = ratio_min, ratio_max
            rng = torch.rand_like(t_valid) * (hi - lo) + lo
            k = (rng * t_valid).clamp(min=1.0).round().to(torch.long)
            max_k = (t_valid - 1).clamp(min=1.0).to(torch.long)
            k = torch.minimum(k, max_k)

        # If prefill is disabled we still return k so the loss can use it.
        if not use_prefill:
            return {"gail_prefix_k": k}

        prompt_ids_list = [self._build_prompt_ids(p) for p in raw_prompts]
        prefix_ids_list = []
        for i in range(len(raw_prompts)):
            prefix_len = int(k[i].item())
            prefix_ids_list.append(gt_input_ids[i, :prefix_len].tolist())

        rollout_prompt_len = self.config.actor_rollout_ref.rollout.prompt_length
        prefill_prompt_ids = []
        for i in range(len(raw_prompts)):
            merged = prompt_ids_list[i] + prefix_ids_list[i]
            if len(merged) > rollout_prompt_len:
                merged = merged[-rollout_prompt_len:]
            prefill_prompt_ids.append(merged)
        suffix_len = (t_valid.to(torch.long) - k).clamp(min=1)

        return {
            "prefill_prompt_ids": prefill_prompt_ids,
            "suffix_length": suffix_len,
            "gail_prefix_k": k,
        }

    # ------------------------------------------------------------------
    # Construct real (ground-truth) sequences
    # ------------------------------------------------------------------

    def _construct_real_sequences(self, batch: DataProto):
        """Given a batch with generated responses + ground_truth texts,
        construct the "real" (chosen) side of the SPIN pair.

        Returns a dict of tensors with the same layout as the generated batch.
        """
        max_prompt_len = self.config.data.max_prompt_length
        max_resp_len = self.config.data.max_response_length

        # Prompt part is shared with the generated batch
        prompt_input_ids = batch.batch["input_ids"][:, :max_prompt_len]      # [B, max_prompt_len]
        prompt_attention_mask = batch.batch["attention_mask"][:, :max_prompt_len]

        # Tokenize ground truths
        ground_truths = list(batch.non_tensor_batch.get("ground_truth", [""] * prompt_input_ids.shape[0]))
        gt_input_ids, gt_attention_mask = self._tokenize_ground_truths(ground_truths, max_resp_len)
        gt_input_ids = gt_input_ids.to(prompt_input_ids.device)
        gt_attention_mask = gt_attention_mask.to(prompt_attention_mask.device)

        # Concatenate prompt + ground-truth response
        real_input_ids = torch.cat([prompt_input_ids, gt_input_ids], dim=1)
        real_attention_mask = torch.cat([prompt_attention_mask, gt_attention_mask], dim=1)

        # Labels: mask prompt part with -100
        real_labels = real_input_ids.clone()
        real_labels[:, :max_prompt_len] = -100
        # Also mask padded response tokens (gt_attention_mask covers [B, max_resp_len])
        real_labels[:, max_prompt_len:][gt_attention_mask == 0] = -100

        # Response mask (for no-padding conversion)
        real_response_mask = gt_attention_mask

        # Responses field (just the response part)
        real_responses = gt_input_ids

        # Position ids
        real_position_ids = real_attention_mask.long().cumsum(dim=-1) - 1
        real_position_ids = real_position_ids * real_attention_mask.long()

        # Prompts field (needed by left_right_2_no_padding)
        real_prompts = prompt_input_ids

        result = {
            "input_ids": real_input_ids,
            "attention_mask": real_attention_mask,
            "labels": real_labels,
            "response_mask": real_response_mask,
            "responses": real_responses,
            "prompts": real_prompts,
            "position_ids": real_position_ids,
        }

        # --- Diagnostic: print on first step ---
        if getattr(self, '_debug_printed_real', False) is False:
            self._debug_printed_real = True
            B = real_input_ids.shape[0]
            valid_resp_tokens = gt_attention_mask.sum(dim=-1).float()  # per-sample
            valid_labels = (real_labels != -100).sum(dim=-1).float()
            print(f"\n{'='*60}")
            print(f"[DEBUG _construct_real_sequences] Step {getattr(self, 'global_steps', '?')}")
            print(f"  batch_size          = {B}")
            print(f"  max_prompt_len      = {max_prompt_len}")
            print(f"  max_resp_len        = {max_resp_len}")
            print(f"  real_input_ids      = {real_input_ids.shape}")
            print(f"  real_attention_mask  = {real_attention_mask.shape}")
            print(f"  real_labels         = {real_labels.shape}")
            print(f"  real_response_mask  = {real_response_mask.shape}  (=gt_attention_mask)")
            print(f"  real_responses      = {real_responses.shape}")
            print(f"  real_prompts        = {real_prompts.shape}")
            print(f"  gt response tokens (valid per sample): "
                  f"min={valid_resp_tokens.min().int().item()}, "
                  f"max={valid_resp_tokens.max().int().item()}, "
                  f"mean={valid_resp_tokens.mean():.1f}")
            print(f"  labels valid tokens (per sample): "
                  f"min={valid_labels.min().int().item()}, "
                  f"max={valid_labels.max().int().item()}, "
                  f"mean={valid_labels.mean():.1f}")
            # Show first sample: first few prompt tokens and first few response tokens
            print(f"  sample[0] prompt ids[:10]   = {prompt_input_ids[0, :10].tolist()}")
            print(f"  sample[0] gt resp ids[:10]  = {gt_input_ids[0, :10].tolist()}")
            print(f"  sample[0] gt text[:80]      = {repr(ground_truths[0][:80])}")
            print(f"{'='*60}\n")

        return result

    def _inject_prompt_tokens(self, batch: DataProto, current_batch_size: int) -> None:
        """在跳过 rollout 时，为 batch 注入 prompt 的 input_ids/attention_mask。"""
        max_prompt_len = self.config.data.max_prompt_length
        pad_token_id = self.tokenizer.pad_token_id or 0
        raw_prompts = list(batch.non_tensor_batch.get("raw_prompt", []))
        if len(raw_prompts) != current_batch_size:
            raise RuntimeError(
                f"[STN/SFT_ONLY] raw_prompt count {len(raw_prompts)} != "
                f"batch size {current_batch_size}; cannot tokenize prompts."
            )
        prompt_id_rows = []
        prompt_mask_rows = []
        for rp in raw_prompts:
            ids = self._build_prompt_ids(rp)
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            if isinstance(ids, list) and len(ids) > 0 and isinstance(ids[0], list):
                ids = ids[0]
            # 左截断保留最新 tokens，和 rollout 行为一致
            if len(ids) > max_prompt_len:
                ids = ids[-max_prompt_len:]
            pad_len = max_prompt_len - len(ids)
            prompt_id_rows.append([pad_token_id] * pad_len + list(ids))
            prompt_mask_rows.append([0] * pad_len + [1] * len(ids))
        prompt_input_ids = torch.tensor(prompt_id_rows, dtype=torch.long)
        prompt_attention_mask = torch.tensor(prompt_mask_rows, dtype=torch.long)
        try:
            batch.batch.del_("dummy_tensor")
        except Exception:
            pass
        batch.batch["input_ids"] = prompt_input_ids
        batch.batch["attention_mask"] = prompt_attention_mask

    def _pad_stn_ids_to_full_seq(self, stn_ids_nested: torch.Tensor, batch_td: TensorDict) -> torch.Tensor:
        """将 rmpad 的 STN 负 token ids 还原为 padded 全序列张量。"""
        indices = tu.get_non_tensor_data(batch_td, "indices", None)
        max_seq_len = tu.get_non_tensor_data(batch_td, "max_seq_len", None)
        if indices is None or max_seq_len is None:
            raise RuntimeError("STN 需要 indices/max_seq_len 才能回填到 padded 序列")
        batch_size = batch_td.batch_size[0]
        stn_ids_rmpad = stn_ids_nested.values() if stn_ids_nested.is_nested else stn_ids_nested
        stn_ids_padded = pad_input(stn_ids_rmpad.unsqueeze(-1), indices, batch_size, max_seq_len)
        return stn_ids_padded.squeeze(-1)

    # ------------------------------------------------------------------
    # Reference log-prob computation
    # ------------------------------------------------------------------

    def _compute_ref_seq_logps(
        self, combined_dp: DataProto
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute sequence-level and token-level reference log-probs.

        The DataProto must contain input_ids, attention_mask, labels, etc.
        for both real and generated sequences packed together.

        Returns:
            ref_seq_logps: [B] sequence-level length-normalized log probabilities
            ref_token_logps: [B, max_response_len] token-level log probabilities
                             (padded, same shape as policy log_probs)
            ref_token_logps_neg: [B, max_response_len] token-level log probs on STN negatives
                                 (None when STN is disabled)
        """
        combined_dp.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        batch_td = combined_dp.to_tensordict()
        batch_td = left_right_2_no_padding(batch_td)
        tu.assign_non_tensor(batch_td, calculate_entropy=False, compute_loss=False)
        if "stn_sampled_token_ids" in batch_td.keys():
            tu.assign_non_tensor(batch_td, stn_use_given_neg_tokens=True)

        output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
        log_probs = tu.get(output, "log_probs")
        log_probs_neg = tu.get(output, "log_probs_neg", None)
        log_probs = no_padding_2_padding(log_probs, batch_td)
        if log_probs_neg is not None:
            log_probs_neg = no_padding_2_padding(log_probs_neg, batch_td)

        # Sequence-level: sum over response tokens (where labels != -100)
        # log_probs is [B, max_response_len] from no_padding_2_padding,
        # but labels is [B, max_prompt_len + max_response_len] (full sequence).
        # Slice labels to the response portion to match log_probs shape.
        labels = combined_dp.batch["labels"]
        max_prompt_len = self.config.data.max_prompt_length
        resp_labels = labels[:, max_prompt_len:]   # [B, max_response_len]
        loss_mask = (resp_labels != -100).to(log_probs.dtype)
        # Length-normalize to match the policy-side normalization in spin_loss().
        # Without this, sum-based logps are ~250x larger for generated (1536 tokens)
        # than real (80 tokens) sequences, causing catastrophic gradient updates.
        token_counts = loss_mask.sum(dim=-1).clamp(min=1)
        seq_logps = (log_probs * loss_mask).sum(dim=-1) / token_counts

        # --- Diagnostic: ref log-probs (first step only) ---
        if getattr(self, '_debug_printed_ref', False) is False:
            self._debug_printed_ref = True
            is_stn = "stn_sampled_token_ids" in combined_dp.batch
            half = seq_logps.shape[0] // 2
            print(f"\n{'='*60}")
            print(f"[DEBUG _compute_ref_seq_logps] Step {getattr(self, 'global_steps', '?')}")
            print(f"  log_probs shape     = {log_probs.shape}")
            print(f"  labels shape        = {labels.shape}")
            print(f"  resp_labels shape   = {resp_labels.shape}")
            print(f"  loss_mask shape     = {loss_mask.shape}")
            print(f"  loss_mask sum/sample: min={loss_mask.sum(-1).min().int().item()}, "
                  f"max={loss_mask.sum(-1).max().int().item()}, "
                  f"mean={loss_mask.sum(-1).mean():.1f}")
            print(f"  seq_logps shape     = {seq_logps.shape}")
            if is_stn:
                print(f"  ref_logps (stn):   mean={seq_logps.mean():.4f}, "
                    f"min={seq_logps.min():.4f}, max={seq_logps.max():.4f}")
            else:
                print(f"  ref_logps (real):  mean={seq_logps[:half].mean():.4f}, "
                    f"min={seq_logps[:half].min():.4f}, max={seq_logps[:half].max():.4f}")
                print(f"  ref_logps (gen):   mean={seq_logps[half:].mean():.4f}, "
                    f"min={seq_logps[half:].min():.4f}, max={seq_logps[half:].max():.4f}")
            print(f"{'='*60}\n")

        return seq_logps, log_probs, log_probs_neg

    # ------------------------------------------------------------------
    # Pack SPIN update batch
    # ------------------------------------------------------------------

    def _pack_spin_update_batch(
        self,
        combined_dp: DataProto,
        ref_seq_logps: torch.Tensor,
        ref_token_logps: torch.Tensor | None = None,
        ref_token_logps_neg: torch.Tensor | None = None,
        is_real_override: torch.Tensor | None = None,
        stn_sampled_token_ids: torch.Tensor | None = None,
        stn_mode: bool = False,
    ):
        # 这里主要解决的是训练稳定性的问题，确保了每个pair 的所有比较对象都是在一个micro batch 内
        """Pack real + generated sequences into a TensorDict for update_actor.

        Fields:
          input_ids, prompts, responses, attention_mask, labels,
          response_mask, position_ids, is_real, reference_logps
        """
        batch = combined_dp.batch
        max_prompt_len = self.config.data.max_prompt_length

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        prompts = batch["prompts"]
        responses = batch["responses"]
        response_mask = batch["response_mask"]
        position_ids = batch.get("position_ids")
        if position_ids is None:
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids = position_ids * attention_mask.long()

        # is_real: interleaved [True, False, ...] by default (SPIN), or overridden for STN.
        if is_real_override is None:
            half = input_ids.shape[0] // 2
            is_real = torch.stack(
                [
                    torch.ones(half, dtype=torch.bool, device=input_ids.device),
                    torch.zeros(half, dtype=torch.bool, device=input_ids.device),
                ],
                dim=1,
            ).flatten(0, 1)
        else:
            is_real = is_real_override

        combined_dp.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

        td_data = {
            "input_ids": input_ids,
            "prompts": prompts,
            "responses": responses,
            "attention_mask": attention_mask,
            "labels": labels,
            "response_mask": response_mask,
            "position_ids": position_ids,
            "is_real": is_real,
            "reference_logps": ref_seq_logps.float(),
        }
        if ref_token_logps is not None:
            td_data["reference_log_probs_token"] = ref_token_logps.float()
        if ref_token_logps_neg is not None:
            td_data["reference_log_probs_token_neg"] = ref_token_logps_neg.float()
        if stn_sampled_token_ids is not None:
            td_data["stn_sampled_token_ids"] = stn_sampled_token_ids
        if "gail_prefix_k" in batch:
            td_data["gail_prefix_k"] = batch["gail_prefix_k"]

        td = tu.get_tensordict(td_data, non_tensor_dict=combined_dp.meta_info)

        td = left_right_2_no_padding(td)

        actor_cfg = self.config.actor_rollout_ref.actor
        tu.assign_non_tensor(
            td,
            num_mini_batch=1,
            epochs=actor_cfg.ppo_epochs,
            seed=actor_cfg.data_loader_seed,
            dataloader_kwargs={"shuffle": False},
            compute_loss=True,
            stn_use_given_neg_tokens=stn_mode,
            calculate_entropy=False,  # True causes OOM (~5GB extra for full logits); use eval_entropy.py offline instead
            _global_step=getattr(self, 'global_steps', 0),
            _total_steps=getattr(self, 'total_training_steps', 1),
        )
        return td

    def _update_actor_spin_proxy(self, combined_dp: DataProto):
        """Compatibility shim: compute ref logps → pack → update_actor."""
        ref_seq_logps, ref_token_logps, ref_token_logps_neg = self._compute_ref_seq_logps(combined_dp)
        batch_td = self._pack_spin_update_batch(
            combined_dp,
            ref_seq_logps,
            ref_token_logps,
            ref_token_logps_neg=ref_token_logps_neg,
        )
        output = self.actor_rollout_wg.update_actor(batch_td)

        try:
            metrics = tu.get(output, "metrics")
        except Exception:
            metrics = {}
        return DataProto.from_dict(tensors={}, meta_info={"metrics": metrics})

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self):
        if self.val_reward_fn is None:
            return {}

        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        sample_inputs, sample_outputs, sample_scores = [], [], []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            pad_size = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)
            test_batch = pad_dataproto_to_divisor(test_batch, pad_size)

            # Pop gen batch
            reward_keys = {"data_source", "reward_model", "extra_info", "uid"} & test_batch.non_tensor_batch.keys()
            non_tensor_keys_to_pop = set(test_batch.non_tensor_batch.keys()) - reward_keys
            test_gen_batch = test_batch.pop(batch_keys=[], non_tensor_batch_keys=list(non_tensor_keys_to_pop))
            test_gen_batch.non_tensor_batch.update(test_batch.non_tensor_batch)

            # Generate
            if not self.async_rollout_mode:
                test_output = self.actor_rollout_wg.generate_sequences(test_gen_batch)
            else:
                test_output = self.async_rollout_manager.generate_sequences(test_gen_batch)
            test_output = unpad_dataproto(test_output, pad_size=pad_size)

            output_ids = test_output.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output)
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)
            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for k, v in result["reward_extra_info"].items():
                    reward_extra_infos_dict[k].extend(v)
            data_source_lst.append(
                test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])
            )

        from verl.trainer.ppo.metric_utils import process_validation_metrics
        data_sources = np.concatenate(data_source_lst, axis=0)
        inputs = [str(x) for x in sample_inputs] if sample_inputs else []
        data_src2var2metric2val = process_validation_metrics(data_sources, inputs, reward_extra_infos_dict)
        metric_dict = {}
        for ds, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max(int(n.split("@")[-1].split("/")[0]) for n in metric2val.keys())
                for mn, mv in metric2val.items():
                    sec = "val-core" if (var_name == core_var and any(mn.startswith(p) for p in ["mean", "maj", "best"]) and f"@{n_max}" in mn) else "val-aux"
                    metric_dict[f"{sec}/{ds}/{var_name}/{mn}"] = mv
        return metric_dict

    # ------------------------------------------------------------------
    # Rollout sample saving (for manual inspection)
    # ------------------------------------------------------------------

    def _save_rollout_samples(
        self,
        batch: DataProto,
        real_data: dict,
        epoch: int,
        num_samples: int = 8,
        gail_prefix_k: Optional[torch.Tensor] = None,
    ):
        """Decode and save a few rollout samples (prompt + gen + GT) to JSON.

        Saved to: <default_local_dir>/rollout_samples/step_<N>.json
        """
        save_dir = os.path.join(
            self.config.trainer.default_local_dir, "rollout_samples"
        )
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"step_{self.global_steps}.json")

        max_prompt_len = self.config.data.max_prompt_length
        tokenizer = self.tokenizer
        bs = min(num_samples, batch.batch["input_ids"].shape[0])

        samples = []
        for i in range(bs):
            # --- Prompt ---
            prompt_ids = batch.batch["input_ids"][i, :max_prompt_len]
            prompt_mask = batch.batch["attention_mask"][i, :max_prompt_len]
            valid_prompt_ids = prompt_ids[prompt_mask.bool()].tolist()
            prompt_text = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)

            # --- Generated response ---
            gen_resp_ids = batch.batch["responses"][i]
            gen_resp_mask = batch.batch["response_mask"][i]
            valid_gen_ids = gen_resp_ids[gen_resp_mask.bool()].tolist()
            gen_text = tokenizer.decode(valid_gen_ids, skip_special_tokens=True)

            # --- Ground-truth response ---
            gt_resp_ids = real_data["responses"][i]
            gt_resp_mask = real_data["response_mask"][i]
            valid_gt_ids = gt_resp_ids[gt_resp_mask.bool()].tolist()
            gt_text = tokenizer.decode(valid_gt_ids, skip_special_tokens=True)

            prefill_prefix_text = ""
            full_generated_response = gen_text
            if gail_prefix_k is not None:
                prefix_len = int(gail_prefix_k[i].item())
                prefix_ids = gt_resp_ids[:prefix_len].tolist()
                prefill_prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=True)
                full_generated_response = prefill_prefix_text + gen_text

            # --- Ground-truth raw text (if available) ---
            gt_raw = ""
            if "ground_truth" in batch.non_tensor_batch:
                gt_raw = str(batch.non_tensor_batch["ground_truth"][i])

            samples.append({
                "index": i,
                "step": self.global_steps,
                "epoch": epoch,
                "prompt_tokens": len(valid_prompt_ids),
                "gen_response_tokens": len(valid_gen_ids),
                "gt_response_tokens": len(valid_gt_ids),
                "prompt": prompt_text,
                "generated_response": gen_text,
                "prefill_prefix_text": prefill_prefix_text,
                "full_generated_response": full_generated_response,
                "ground_truth_response": gt_text,
                "ground_truth_raw": gt_raw,
            })

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)

        print(f"[Step {self.global_steps}] Saved {len(samples)} rollout samples to {save_path}")

    def _save_stn_samples(
        self,
        batch: DataProto,
        real_data: dict,
        epoch: int,
        num_samples: int = 8,
    ):
        """Decode and save STN training samples (prompt + teacher response) to JSON.

        In STN mode there is no student rollout, so we log the teacher data
        that the model is being trained on, along with per-token logp
        statistics when available.

        Saved to: <default_local_dir>/rollout_samples/step_<N>.json
        """
        save_dir = os.path.join(
            self.config.trainer.default_local_dir, "rollout_samples"
        )
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"step_{self.global_steps}.json")

        max_prompt_len = self.config.data.max_prompt_length
        tokenizer = self.tokenizer
        bs = min(num_samples, real_data["input_ids"].shape[0])

        samples = []
        for i in range(bs):
            # --- Prompt ---
            prompt_ids = real_data["input_ids"][i, :max_prompt_len]
            prompt_mask = real_data["attention_mask"][i, :max_prompt_len]
            valid_prompt_ids = prompt_ids[prompt_mask.bool()].tolist()
            prompt_text = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)

            # --- Teacher response (= ground truth) ---
            gt_resp_ids = real_data["responses"][i]
            gt_resp_mask = real_data["response_mask"][i]
            valid_gt_ids = gt_resp_ids[gt_resp_mask.bool()].tolist()
            gt_text = tokenizer.decode(valid_gt_ids, skip_special_tokens=True)

            # --- Ground-truth raw text (if available) ---
            gt_raw = ""
            if "ground_truth" in batch.non_tensor_batch:
                gt_raw = str(batch.non_tensor_batch["ground_truth"][i])

            samples.append({
                "index": i,
                "step": self.global_steps,
                "epoch": epoch,
                "mode": "told_sft_bt",
                "prompt_tokens": len(valid_prompt_ids),
                "teacher_response_tokens": len(valid_gt_ids),
                "prompt": prompt_text,
                "teacher_response": gt_text,
                "ground_truth_raw": gt_raw,
            })

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)

        print(f"[Step {self.global_steps}] [STN] Saved {len(samples)} training samples to {save_path}")

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def _save_checkpoint(self):
        local_dir = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        actor_local = os.path.join(local_dir, "actor")
        actor_remote = (
            None if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )
        max_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None)
        self.actor_rollout_wg.save_checkpoint(actor_local, actor_remote, self.global_steps, max_ckpt_to_keep=max_keep)

        # Save dataloader
        dl_path = os.path.join(local_dir, "data.pt")
        os.makedirs(local_dir, exist_ok=True)
        torch.save(self.train_dataloader.state_dict(), dl_path)

    def _load_checkpoint(self):
        cfg = self.config.trainer
        if cfg.resume_mode == "disable":
            return None
        if cfg.resume_mode == "auto":
            ckpt_path = find_latest_ckpt_path(cfg.default_local_dir)
            if ckpt_path is None:
                return None
        elif cfg.resume_mode == "resume_path":
            ckpt_path = cfg.resume_from_path
            if not os.path.isabs(ckpt_path):
                ckpt_path = os.path.join(os.getcwd(), ckpt_path)
        else:
            return None

        print(f"[TOLD] Resuming from {ckpt_path}")
        step = int(ckpt_path.split("global_step_")[-1])
        actor_path = os.path.join(ckpt_path, "actor")
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=cfg.del_local_ckpt_after_load)
        dl_path = os.path.join(ckpt_path, "data.pt")
        if os.path.exists(dl_path):
            self.train_dataloader.load_state_dict(torch.load(dl_path, weights_only=False))
        return step

    # ------------------------------------------------------------------
    # Balance batch across DP ranks
    # ------------------------------------------------------------------

    def _balance_batch(self, batch: DataProto, metrics):
        attention_mask = batch.batch["attention_mask"]
        bs = attention_mask.shape[0]
        seqlen_lst = attention_mask.view(bs, -1).sum(-1).tolist()
        world_size = self.actor_rollout_wg.world_size
        partitions = get_seqlen_balanced_partitions(seqlen_lst, k_partitions=world_size, equal_size=True)
        global_idx = torch.tensor([j for p in partitions for j in p])
        batch.reorder(global_idx)
        metrics.update(log_seqlen_unbalance(seqlen_lst, partitions, prefix="global_seqlen"))
        return global_idx

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit_told(self):
        """Original SPIN training loop on the new verl architecture."""
        from omegaconf import OmegaConf as _OC

        # ---- Graceful shutdown on SIGTERM/SIGINT (kill / Ctrl-C) ----
        # When user kills the job, finish the current step then exit the loop
        # so the post-loop _save_checkpoint() fires and we don't lose progress.
        self._graceful_stop = False

        def _graceful_handler(signum, frame):
            sig_name = signal.Signals(signum).name
            print(f"\n[SPIN] Received {sig_name}; will save checkpoint after current step and exit.")
            self._graceful_stop = True

        try:
            signal.signal(signal.SIGTERM, _graceful_handler)
            signal.signal(signal.SIGINT, _graceful_handler)
        except (ValueError, OSError) as e:
            # signal.signal only works on the main thread of the main interpreter
            print(f"[SPIN] Warning: could not install signal handlers ({e}). Kill will not auto-save.")

        logger = None
        try:
            logger = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=_OC.to_container(self.config, resolve=True, throw_on_missing=False),
            )
        except Exception as e:
            print(f"Warning: Failed to init logger: {e}")

        self.global_steps = 0
        loaded_step = self._load_checkpoint()
        self.global_steps = loaded_step + 1 if loaded_step else 1

        # STN fast path skips rollout entirely — vLLM stays asleep, so any
        # FSDP→vLLM wake_up / weight sync is both unnecessary and unsafe
        # (we hit `cumem_allocator: CUDA Error: invalid argument` on wake_up
        # when the actor FSDP has already grabbed the GPU). Gate it.
        from .losses import resolve_stn_mode

        self._stn_mode = resolve_stn_mode(self.config.get("algorithm", {}))

        if not self._stn_mode:
            # Sync FSDP actor weights to vLLM before first rollout
            print("[SPIN] Syncing FSDP actor weights to vLLM (initial update_weights)...")
            self.checkpoint_manager.update_weights(self.global_steps)
            print("[SPIN] Initial weight sync complete.")
        else:
            print("[STN fast path] skipping initial FSDP→vLLM weight sync (vLLM unused).")

        if not self.use_reference_policy:
            print("WARNING: SPIN requires a reference model. Set actor.use_kl_loss=true or algorithm.use_kl_in_reward=true")

        # Pre-train validation
        if self.val_reward_fn and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            if logger and val_metrics:
                logger.log(data=val_metrics, step=max(0, self.global_steps - 1))
            if self.config.trainer.get("val_only", False):
                if logger and hasattr(logger, "finish"):
                    logger.finish()
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="SPIN Training")
        last_val_metrics = None
        should_stop = False

        for epoch in range(self.config.trainer.total_epochs):
            if should_stop:
                break
            train_iterator = iter(self.train_dataloader)

            for batch_idx, batch_dict in enumerate(train_iterator):
                if self.global_steps > self.total_training_steps:
                    should_stop = True
                    break

                metrics = {}
                timing_raw = {}

                try:
                    with _timer("step", timing_raw):
                        batch: DataProto = DataProto.from_single_dict(batch_dict)
                        current_batch_size = batch.batch.batch_size[0]

                        # ---- Reference model update ----
                        # Controlled by algorithm.ref_sync_freq (int, default 0):
                        #   * <= 0 : sync at epoch boundaries only (original
                        #            SPIN paper schedule; "我这里执行一个不更新的exp").
                        #   *  > 0 : also sync every N completed optimizer
                        #            steps. Approximates the tau -> 0 limit of
                        #            the EMA reference update advocated in
                        #            NOTES/算法设计.md §3.6.
                        _algo_cfg = self.config.get("algorithm", {})
                        _disable_ref_sync = bool(_algo_cfg.get("disable_ref_sync", False))
                        _ref_sync_freq = int(_algo_cfg.get("ref_sync_freq", 0))
                        _do_sync = False
                        _sync_reason = ""
                        if self.use_reference_policy:
                            if _disable_ref_sync:
                                if self.global_steps == 1 and batch_idx == 0 and epoch == 0:
                                    print("[Ref sync] disable_ref_sync=true: skip all reference syncs (epoch-boundary + periodic)")
                            else:
                                if batch_idx == 0 and epoch > 0:
                                    _do_sync = True
                                    _sync_reason = f"epoch boundary (epoch={epoch})"
                                elif _ref_sync_freq > 0 and self.global_steps > 0 \
                                        and self.global_steps % _ref_sync_freq == 0:
                                    _do_sync = True
                                    _sync_reason = f"step={self.global_steps} mod {_ref_sync_freq}"
                        if _do_sync:
                            print(f"[Ref sync] {_sync_reason}: syncing reference model from actor")
                            try:
                                tmp_path = "/tmp/spin_actor_state"
                                self.actor_rollout_wg.save_checkpoint(tmp_path)
                                self.ref_policy_wg.load_ref_checkpoint(tmp_path, None, True)
                            except Exception as e:
                                print(f"ERROR syncing ref model: {e}")
                                traceback.print_exc()

                        # ---- Pop gen batch ----
                        original_non_tensor = batch.non_tensor_batch

                        # SFT-only fast path: when ratio_min == ratio_max == 1.0
                        # the loss is pure SFT on the teacher prefix and
                        # zero-masks the gen-side contribution.  Rollout is
                        # therefore wasted work — skip it entirely.  Only
                        # supported in async_rollout_mode (the script default),
                        # since in async mode `pop(batch_keys=[])` keeps
                        # batch.batch tensors intact for `_construct_real_sequences`.
                        _algo_cfg = self.config.get("algorithm", {})
                        from .losses import resolve_loss_name, resolve_stn_mode

                        stn_mode = resolve_stn_mode(_algo_cfg)
                        sft_only_mode = (
                            resolve_loss_name(_algo_cfg) == "gail_distill"
                            and float(_algo_cfg.get("gail_ratio_min", 0.2)) == 1.0
                            and float(_algo_cfg.get("gail_ratio_max", 0.8)) == 1.0
                            and self.async_rollout_mode
                            and not stn_mode
                        )
                        if stn_mode:
                            gen_batch = None  # STN：完全跳过 student rollout
                            if self.global_steps == 1:
                                loss_type = resolve_loss_name(_algo_cfg)
                                print(
                                    f"\n{'='*60}\n[STN fast path] loss={loss_type} → rollout disabled\n{'='*60}\n"
                                )
                        elif sft_only_mode:
                            gen_batch = None  # never used
                            if self.global_steps == 1:
                                print(f"\n{'='*60}\n[SFT_ONLY fast path] "
                                      f"ratio_min=ratio_max=1.0 → rollout disabled\n{'='*60}\n")
                        elif self.async_rollout_mode:
                            reward_keys = {"data_source", "reward_model", "extra_info", "uid"} & batch.non_tensor_batch.keys()
                            non_tensor_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
                            gen_batch = batch.pop(batch_keys=[], non_tensor_batch_keys=list(non_tensor_keys_to_pop))
                            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)
                        else:
                            gen_batch = batch.pop(
                                batch_keys=["input_ids", "attention_mask"],
                                non_tensor_batch_keys=["raw_prompt_ids"] if "raw_prompt_ids" in batch.non_tensor_batch else [],
                            )

                        if not sft_only_mode and not stn_mode:
                            # SPIN: n=1 (only need one generated response per prompt)
                            gen_batch = gen_batch.repeat(repeat_times=1, interleave=True)
                            if self.async_rollout_mode:
                                gen_batch.meta_info["global_steps"] = self.global_steps

                            # ---- Generate sequences (rejected side) ----
                            gail_prefix_k = None
                            gail_prefill = self._prepare_gail_prefill(gen_batch)
                            if gail_prefill is not None:
                                if "prefill_prompt_ids" in gail_prefill:
                                    gen_batch.non_tensor_batch["prompt_ids"] = np.array(
                                        gail_prefill["prefill_prompt_ids"], dtype=object
                                    )
                                    gen_batch.non_tensor_batch["response_length"] = np.array(
                                        gail_prefill["suffix_length"].cpu().tolist(), dtype=np.int64
                                    )
                                gail_prefix_k = gail_prefill.get("gail_prefix_k")

                            with _timer("gen", timing_raw):
                                if not self.async_rollout_mode:
                                    gen_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                                else:
                                    gen_output = self.async_rollout_manager.generate_sequences(gen_batch)
                                    # Free vLLM GPU memory after generation, before FSDP training.
                                    # Matches PPO trainer pattern: generate → sleep → train → update_weights
                                    self.checkpoint_manager.sleep_replicas()

                            # ---- Union and compute response mask ----
                            batch.non_tensor_batch = original_non_tensor
                            batch.non_tensor_batch["uid"] = np.array(
                                [str(uuid.uuid4()) for _ in range(current_batch_size)], dtype=object
                            )
                            batch = batch.repeat(repeat_times=1, interleave=True)
                            batch = batch.union(gen_output)

                            resp_len = batch.batch["responses"].shape[1]
                            batch.batch["response_mask"] = batch.batch["attention_mask"][:, -resp_len:]

                            if self.config.trainer.balance_batch:
                                reorder_idx = self._balance_batch(batch, metrics)
                                if gail_prefix_k is not None:
                                    gail_prefix_k = gail_prefix_k[reorder_idx]

                            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                        else:
                            # ===== SFT-only fast path =====
                            # No rollout; gen-side will be a clone of real-side.
                            # TOLDDataset only puts a `dummy_tensor` into
                            # batch.batch because the prompt is normally
                            # tokenized by the rollout worker. Since we skip
                            # rollout, we must tokenize the prompts ourselves
                            # here and inject `input_ids` / `attention_mask`
                            # into batch.batch so _construct_real_sequences
                            # can slice the prompt half.
                            gail_prefix_k = None
                            batch.non_tensor_batch["uid"] = np.array(
                                [str(uuid.uuid4()) for _ in range(current_batch_size)], dtype=object
                            )
                            batch = batch.repeat(repeat_times=1, interleave=True)

                            self._inject_prompt_tokens(batch, current_batch_size)

                            batch.meta_info["global_token_num"] = torch.sum(
                                batch.batch["attention_mask"], dim=-1
                            ).tolist()

                        # ---- Construct real (ground-truth) sequences ----
                        with _timer("construct_real", timing_raw):
                            real_data = self._construct_real_sequences(batch)
                            if stn_mode:
                                # STN 没有 rollout，补上 response_mask 供统计使用
                                batch.batch["response_mask"] = real_data["response_mask"]
                                # 统计指标需要 responses 字段
                                batch.batch["responses"] = real_data["responses"]
                                # Bug fix: compute_spin_metrics needs 'prompts'
                                batch.batch["prompts"] = real_data["prompts"]

                        # ---- Save rollout samples for manual inspection ----
                        sample_freq = _OC.select(self.config.trainer, "sample_save_freq",
                                                 default=_OC.select(self.config.trainer, "save_freq", default=-1))
                        # Always save on step 1 (pre-training baseline) + at regular intervals
                        should_save_samples = (self.global_steps == 1) or (sample_freq > 0 and self.global_steps % sample_freq == 0)
                        if should_save_samples and not sft_only_mode:
                            try:
                                n_samples = _OC.select(self.config.trainer, "sample_save_count", default=8)
                                if stn_mode:
                                    self._save_stn_samples(
                                        batch,
                                        real_data,
                                        epoch=epoch,
                                        num_samples=n_samples,
                                    )
                                else:
                                    self._save_rollout_samples(
                                        batch,
                                        real_data,
                                        epoch=epoch,
                                        num_samples=n_samples,
                                        gail_prefix_k=gail_prefix_k,
                                    )
                            except Exception as e:
                                print(f"WARNING: Failed to save rollout samples: {e}")
                                traceback.print_exc()

                        # --- Diagnostic: generated side shapes (first step only) ---
                        if self.global_steps == 1 and not sft_only_mode and not stn_mode:
                            _gen_input_ids = batch.batch["input_ids"]
                            _gen_attn = batch.batch["attention_mask"]
                            _gen_resp = batch.batch["responses"]
                            _gen_resp_mask = batch.batch["response_mask"]
                            _gen_valid = _gen_attn.sum(dim=-1).float()
                            _gen_resp_valid = _gen_resp_mask.sum(dim=-1).float()
                            print(f"\n{'='*60}")
                            print(f"[DEBUG generated side] Step {self.global_steps}")
                            print(f"  gen input_ids       = {_gen_input_ids.shape}")
                            print(f"  gen attention_mask  = {_gen_attn.shape}")
                            print(f"  gen responses       = {_gen_resp.shape}")
                            print(f"  gen response_mask   = {_gen_resp_mask.shape}")
                            print(f"  gen valid seq tokens:  min={_gen_valid.min().int().item()}, max={_gen_valid.max().int().item()}, mean={_gen_valid.mean():.1f}")
                            print(f"  gen valid resp tokens: min={_gen_resp_valid.min().int().item()}, max={_gen_resp_valid.max().int().item()}, mean={_gen_resp_valid.mean():.1f}")
                            print(f"  sample[0] gen resp ids[:10] = {_gen_resp[0, :10].tolist()}")
                            print(f"{'='*60}\n")

                        # ---- Create combined batch (real + generated, or STN-only) ----
                        with _timer("pack_combined", timing_raw):
                            if stn_mode:
                                combined_tensors = dict(real_data)
                                # 先用 actor forward 采样负 token（避免 rollout）
                                algo_cfg = self.config.get("algorithm", {})
                                stn_neg_sampling_temp = float(
                                    algo_cfg.get("stn_neg_sampling_temp", 1.0)
                                )
                                stn_neg_sampling_top_p = float(
                                    algo_cfg.get("stn_neg_sampling_top_p", 1.0)
                                )
                                stn_dp = DataProto.from_dict(
                                    tensors=combined_tensors,
                                    meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature},
                                )
                                stn_td = stn_dp.to_tensordict()
                                stn_td = left_right_2_no_padding(stn_td)
                                tu.assign_non_tensor(
                                    stn_td,
                                    calculate_entropy=False,
                                    compute_loss=False,
                                    stn_sample_neg_tokens=True,
                                    stn_use_given_neg_tokens=False,
                                    stn_neg_sampling_temp=stn_neg_sampling_temp,
                                    stn_neg_sampling_top_p=stn_neg_sampling_top_p,
                                )
                                stn_output = self.actor_rollout_wg.compute_log_prob(stn_td)
                                stn_ids_nested = tu.get(stn_output, "stn_sampled_token_ids", None)
                                if stn_ids_nested is None:
                                    raise RuntimeError("STN 采样失败：未返回 stn_sampled_token_ids")
                                stn_sampled_token_ids = self._pad_stn_ids_to_full_seq(stn_ids_nested, stn_td)
                                combined_tensors["stn_sampled_token_ids"] = stn_sampled_token_ids
                                combined_dp = DataProto.from_dict(
                                    tensors=combined_tensors,
                                    meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature},
                                )
                            else:
                                combined_tensors = {}
                                for key in real_data:
                                    if sft_only_mode:
                                        # No rollout: gen side is a clone of real side.
                                        gen_key_data = real_data[key].clone()
                                    else:
                                        gen_key_data = batch.batch.get(key)
                                    if gen_key_data is None:
                                        # Derive from batch for generated side
                                        if key == "labels":
                                            max_prompt_len = self.config.data.max_prompt_length
                                            gen_key_data = batch.batch["input_ids"].clone()
                                            gen_key_data[:, :max_prompt_len] = -100
                                            # Mask padded response tokens (resp_mask is [B, max_resp_len]
                                            # but gen_key_data is [B, max_prompt_len + max_resp_len])
                                            resp_mask = batch.batch["response_mask"]
                                            gen_key_data[:, max_prompt_len:][resp_mask == 0] = -100
                                        elif key == "response_mask":
                                            gen_key_data = batch.batch["response_mask"]
                                        elif key == "responses":
                                            gen_key_data = batch.batch["responses"]
                                        elif key == "prompts":
                                            max_prompt_len = self.config.data.max_prompt_length
                                            gen_key_data = batch.batch["input_ids"][:, :max_prompt_len]
                                        elif key == "position_ids":
                                            am = batch.batch["attention_mask"]
                                            gen_key_data = am.long().cumsum(dim=-1) - 1
                                            gen_key_data = gen_key_data * am.long()
                                        else:
                                            continue
                                    # Interleave to keep real/gen pairs inside micro-batches.
                                    combined_tensors[key] = torch.stack(
                                        [real_data[key], gen_key_data], dim=1
                                    ).flatten(0, 1)

                                if gail_prefix_k is not None:
                                    gail_prefix_k = gail_prefix_k.to(real_data["input_ids"].device)
                                    combined_tensors["gail_prefix_k"] = torch.stack(
                                        [gail_prefix_k, gail_prefix_k], dim=1
                                    ).flatten(0, 1)

                                combined_dp = DataProto.from_dict(
                                    tensors=combined_tensors,
                                    meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature},
                                )

                        # --- Diagnostic: combined batch shapes (first step only) ---
                        if self.global_steps == 1:
                            print(f"\n{'='*60}")
                            print(f"[DEBUG combined batch] Step {self.global_steps}")
                            for k, v in combined_dp.batch.items():
                                print(f"  {k:25s} = {v.shape}  dtype={v.dtype}")
                            _comb_labels = combined_dp.batch['labels']
                            _real_half = _comb_labels[:_comb_labels.shape[0]//2]
                            _gen_half = _comb_labels[_comb_labels.shape[0]//2:]
                            print(f"  labels valid (real half):  {(_real_half != -100).sum(dim=-1).float().mean():.1f} avg tokens")
                            print(f"  labels valid (gen  half):  {(_gen_half != -100).sum(dim=-1).float().mean():.1f} avg tokens")
                            print(f"{'='*60}\n")

                        # ---- Compute reference log-probs ----
                        with _timer("ref_log_prob", timing_raw):
                            if self.use_reference_policy:
                                try:
                                    ref_seq_logps, ref_token_logps, ref_token_logps_neg = self._compute_ref_seq_logps(
                                        combined_dp
                                    )
                                except Exception as e:
                                    print(f"ERROR computing ref log probs: {e}")
                                    traceback.print_exc()
                                    ref_seq_logps = torch.zeros(combined_dp.batch["input_ids"].shape[0],
                                                                 dtype=torch.float32,
                                                                 device=combined_dp.batch["input_ids"].device)
                                    ref_token_logps = None
                                    ref_token_logps_neg = None
                            else:
                                ref_seq_logps = torch.zeros(combined_dp.batch["input_ids"].shape[0],
                                                             dtype=torch.float32,
                                                             device=combined_dp.batch["input_ids"].device)
                                ref_token_logps = None
                                ref_token_logps_neg = None

                        # ---- Pack SPIN update batch and update actor ----
                        actor_output = None
                        if self.config.trainer.critic_warmup <= self.global_steps:
                            with _timer("update_actor", timing_raw):
                                if stn_mode:
                                    if not self.use_reference_policy:
                                        raise RuntimeError("IGD-STN requires reference policy (use_kl_loss=true)")
                                    if ref_token_logps_neg is None:
                                        raise RuntimeError("IGD-STN requires ref_token_logps_neg")
                                    is_real_override = torch.ones(
                                        combined_dp.batch["input_ids"].shape[0],
                                        dtype=torch.bool,
                                        device=combined_dp.batch["input_ids"].device,
                                    )
                                    spin_td = self._pack_spin_update_batch(
                                        combined_dp,
                                        ref_seq_logps,
                                        ref_token_logps,
                                        ref_token_logps_neg=ref_token_logps_neg,
                                        is_real_override=is_real_override,
                                        stn_sampled_token_ids=combined_dp.batch["stn_sampled_token_ids"],
                                        stn_mode=True,
                                    )
                                else:
                                    spin_td = self._pack_spin_update_batch(
                                        combined_dp,
                                        ref_seq_logps,
                                        ref_token_logps,
                                        ref_token_logps_neg=ref_token_logps_neg,
                                    )
                                output = self.actor_rollout_wg.update_actor(spin_td)
                                try:
                                    actor_metrics = tu.get(output, "metrics")
                                except Exception:
                                    actor_metrics = {}
                                actor_output = DataProto.from_dict(tensors={}, meta_info={"metrics": actor_metrics})

                            if not getattr(self, "_debug_printed_actor_metrics", False):
                                self._debug_printed_actor_metrics = True
                                metric_keys = list(actor_metrics.keys()) if isinstance(actor_metrics, dict) else []
                                print("\n" + "=" * 60)
                                print("[DEBUG actor_metrics] First update_actor")
                                print(f"  type: {type(actor_metrics)}")
                                print(f"  keys: {metric_keys[:50]}")
                                print("=" * 60 + "\n")

                            if actor_output is not None and "metrics" in actor_output.meta_info:
                                reduced_actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                                metrics.update(reduced_actor_metrics)
                                if not getattr(self, "_debug_printed_reduced_metrics", False):
                                    self._debug_printed_reduced_metrics = True
                                    debug_keys = [k for k in reduced_actor_metrics.keys() if "loss" in k or k.startswith("actor/")]
                                    print("\n" + "=" * 60)
                                    print("[DEBUG reduced_actor_metrics] First reduce_metrics")
                                    print(f"  keys: {debug_keys}")
                                    print("=" * 60 + "\n")

                            # Sync updated FSDP actor weights to vLLM for next rollout.
                            # STN: vLLM is never used, so skip the sync (avoids cumem wake_up crash).
                            if not self._stn_mode:
                                with _timer("update_weights", timing_raw):
                                    self.checkpoint_manager.update_weights(self.global_steps)

                        # ---- Validation ----
                        test_freq = _OC.select(self.config.trainer, "test_freq", default=-1)
                        is_last_step = self.global_steps >= self.total_training_steps
                        if (self.val_reward_fn is not None and test_freq > 0
                                and (is_last_step or self.global_steps % test_freq == 0)):
                            with _timer("testing", timing_raw):
                                val_metrics = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                            if val_metrics:
                                metrics["time/validation_run"] = timing_raw.get("testing", 0)
                                metrics.update(val_metrics)

                        # ---- Save checkpoint ----
                        save_freq = _OC.select(self.config.trainer, "save_freq", default=-1)
                        if save_freq > 0 and (is_last_step or self.global_steps % save_freq == 0):
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()
                            metrics["time/save_checkpoint"] = timing_raw.get("save_checkpoint", 0)
                            self._maybe_trigger_async_eval()

                    # ---- Metrics ----
                    metrics.update(compute_spin_metrics(batch))
                    # Timing/throughput metrics require "responses" in batch,
                    # which is absent in sft_only_mode (no rollout).  Skip them.
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    if "responses" in batch.batch:
                        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                        if "step" in timing_raw:
                            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                    self._wall_time_sec_cum += float(timing_raw.get("step", 0.0))
                    metrics["wall_time_sec_cum"] = self._wall_time_sec_cum
                    metrics["gpu_hours_cum"] = self._wall_time_sec_cum * float(n_gpus) / 3600.0

                    self._refresh_async_eval_metrics()
                    self._write_train_jsonl(metrics, epoch=epoch, batch_idx=batch_idx)
                    self._write_mech_jsonl(metrics)

                    log_freq = _OC.select(self.config.trainer, "log_freq", default=1)
                    if logger and self.global_steps % log_freq == 0:
                        try:
                            if not getattr(self, "_debug_printed_log_metrics", False):
                                self._debug_printed_log_metrics = True
                                debug_keys = [k for k in metrics.keys() if "loss" in k or k.startswith("actor/")]
                                debug_types = {k: type(metrics[k]).__name__ for k in debug_keys}
                                print("\n" + "=" * 60)
                                print("[DEBUG log_metrics] First log payload")
                                print(f"  keys: {debug_keys}")
                                print(f"  types: {debug_types}")
                                print("=" * 60 + "\n")
                            logger.log(
                                data=_sanitize_metrics_for_logging(metrics),
                                step=self.global_steps,
                            )
                        except Exception as e:
                            print(f"Logging failed: {e}")

                    progress_bar.set_postfix({
                        k: f"{v:.3f}" if isinstance(v, float) else v
                        for k, v in metrics.items() if isinstance(v, (int, float))
                    })

                except Exception as e:
                    print(f"\n!!!! ERROR at step {self.global_steps} !!!!")
                    traceback.print_exc()
                    should_stop = True
                    break

                if is_last_step or should_stop:
                    break

                # Graceful shutdown: requested via SIGTERM/SIGINT
                if getattr(self, "_graceful_stop", False):
                    print(f"[SPIN] Graceful stop at step {self.global_steps}; exiting training loop to save checkpoint.")
                    should_stop = True
                    break

                self.global_steps += 1
                progress_bar.update(1)

            if hasattr(self.train_dataloader, "reset"):
                try:
                    self.train_dataloader.reset()
                except Exception:
                    pass
            if should_stop:
                break

        # ---- Final cleanup ----
        progress_bar.close()
        final_step = max(0, self.global_steps)
        print(f"SPIN training finished at step {final_step}")

        save_freq = _OC.select(self.config.trainer, "save_freq", default=-1)
        if not self.config.trainer.get("val_only", False) and (save_freq <= 0 or final_step % save_freq != 0):
            self._save_checkpoint()

        if self.val_reward_fn and last_val_metrics is None and not self.config.trainer.get("val_only", False):
            last_val_metrics = self._validate()
            if last_val_metrics and logger:
                try:
                    logger.log(data=last_val_metrics, step=final_step)
                except Exception:
                    pass

        if logger and hasattr(logger, "finish"):
            logger.finish()
        print("SPIN training run complete.")
