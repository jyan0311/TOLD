"""Minimal config validation for TOLD IGD training."""

from omegaconf import DictConfig


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

    real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
    assert real_train_batch_size % n_gpus == 0, (
        f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."
    )

    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        settings = {
            "actor_rollout_ref.actor": "micro_batch_size",
            "critic": "micro_batch_size",
            "reward_model": "micro_batch_size",
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }
        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"
            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")
            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. "
                    f"Please remove '{name}.{param}' because only '*_{param_per_gpu}' is supported."
                )

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        check_mutually_exclusive(
            config.actor_rollout_ref.actor.ppo_micro_batch_size,
            config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
            "actor_rollout_ref.actor",
        )
        if use_reference_policy:
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if use_critic and not config.critic.use_dynamic_bsz:
        check_mutually_exclusive(
            config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic"
        )

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
        sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
        if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
            assert (
                config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size
                == 0
            )
            assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

    assert config.actor_rollout_ref.actor.loss_agg_mode in [
        "token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-mean",
    ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

    if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
        if (
            config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
            or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
        ):
            assert config.actor_rollout_ref.model.use_remove_padding, (
                "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
            )

    print("[validate_config] All configuration checks passed successfully!")
