# Pre-Reshaping Baseline Experiment
# This script demonstrates the pre-reshaping method that applies temperature scaling
# only within a pre-selected token subset while preserving probabilities outside.
#
# Key parameters:
#   - pre_reshaping.enabled: Enable/disable pre-reshaping
#   - pre_reshaping.mode: 'nucleus' (top-p) or 'topk' (top-k) selection
#   - pre_reshaping.p_pre: Nucleus probability threshold (for mode='nucleus')
#   - pre_reshaping.k_pre: Top-k count (for mode='topk')
#   - pre_reshaping.tau_pre: Temperature for reshaping within the selected set
#     * tau_pre < 1.0: sharpen (more deterministic within R_pre)
#     * tau_pre > 1.0: flatten (more exploration within R_pre)

set -x

MAX_RESPONSE_LENGTH=8192
ENTROPY_COEFF=0

# Pre-reshaping parameters
PRE_RESHAPING_MODE="nucleus"  # or "topk"
PRE_P=0.99                    # nucleus threshold (used when mode=nucleus)
PRE_K=2                      # top-k count (used when mode=topk)
PRE_TAU=2                   # temperature for reshaping within R_pre

EXPERIMENT_NAME="ppo_pre_reshaping_${PRE_RESHAPING_MODE}_p${PRE_P}_tau${PRE_TAU}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    data.train_files=$HOME/data/math/train.parquet \
    data.val_files=$HOME/data/math/test.parquet \
    data.train_batch_size=512 \
    data.max_prompt_length=1024 \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$HOME/model/Qwen/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF} \
    +actor_rollout_ref.actor.calculate_topk_prob_sum=True \
    +actor_rollout_ref.actor.topk_for_prob_sum=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    +actor_rollout_ref.rollout.pre_reshaping.enabled=True \
    +actor_rollout_ref.rollout.pre_reshaping.mode=${PRE_RESHAPING_MODE} \
    +actor_rollout_ref.rollout.pre_reshaping.p_pre=${PRE_P} \
    +actor_rollout_ref.rollout.pre_reshaping.k_pre=${PRE_K} \
    +actor_rollout_ref.rollout.pre_reshaping.tau_pre=${PRE_TAU} \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.optim.lr_warmup_steps_ratio=0.05 \
    critic.model.path="$HOME/model/Qwen/Qwen2.5-1.5B-Instruct" \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=16 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='bushiyan_tre_math_1.5b' \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=0 $@
