# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Pre-Reshaping Logits Processor for vLLM.

This module implements the pre-reshaping baseline method that:
1. Identifies a pre-selection set R_pre(s) from the original next-token distribution
2. Applies temperature scaling only within the selected set, leaving remaining tokens unchanged

The key insight is that p_pre/k_pre only defines WHERE to apply reshaping;
it is NOT the final decoding truncation.

Mathematical formulation:
Given original logits z ∈ R^|A| at state s:

- Pre-selection set R_pre(s):
  - Pre-Nucleus Reshaping: R_pre(s) is the nucleus set determined by p_pre
  - Pre-TopK Reshaping: R_pre(s) is the top-k set determined by k_pre

Let:
  S_R = sum_{b in R_pre(s)} exp(z_b)
  S_{R,tau} = sum_{b in R_pre(s)} exp(z_b / tau_pre)

The pre-reshaped logits z_hat are:
  z_hat_a = z_a / tau_pre + log(S_R / S_{R,tau}),  if a in R_pre(s)
  z_hat_a = z_a,                                    if a not in R_pre(s)

Applying softmax to z_hat has the effect that:
- Within R_pre(s): relative probabilities are reshaped by tau_pre
- Outside R_pre(s): probabilities remain exactly unchanged
"""

from typing import List, Optional

import torch


class PreReshapingLogitsProcessor:
    """
    Pre-reshaping logits processor that applies temperature scaling
    only within a pre-selected token subset while preserving probabilities
    of tokens outside the subset.

    Args:
        p_pre: Nucleus probability threshold for Pre-Nucleus Reshaping.
               When set, R_pre(s) is the smallest set of tokens whose
               cumulative probability >= p_pre.
        k_pre: Top-k count for Pre-TopK Reshaping.
               When set, R_pre(s) contains the k_pre highest probability tokens.
        tau_pre: Temperature parameter for reshaping within R_pre(s).
                 tau_pre < 1.0: sharpen distribution (more deterministic)
                 tau_pre > 1.0: flatten distribution (more exploration)
                 tau_pre = 1.0: no change (identity transformation)

    Note:
        - Only one of p_pre or k_pre should be set (not both).
        - If neither is set, the processor acts as identity (no change).
    """

    def __init__(
        self,
        p_pre: Optional[float] = None,
        k_pre: Optional[int] = None,
        tau_pre: float = 1.0,
    ):
        if p_pre is not None and k_pre is not None:
            raise ValueError("Only one of p_pre or k_pre should be set, not both.")

        self.p_pre = p_pre
        self.k_pre = k_pre
        self.tau_pre = tau_pre

        # Skip processing if no reshaping is configured or tau is 1.0
        self.enabled = (p_pre is not None or k_pre is not None) and tau_pre != 1.0

    def __call__(
        self,
        token_ids: List[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply pre-reshaping to logits.

        Args:
            token_ids: List of token IDs generated so far (not used in this processor).
            logits: Raw logits from the model, shape (vocab_size,) or (batch_size, vocab_size).

        Returns:
            Pre-reshaped logits with the same shape as input.
        """
        if not self.enabled:
            return logits

        # Handle both 1D and 2D logits
        original_shape = logits.shape
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        z = logits  # (batch_size, vocab_size)

        # Step 1: Compute original probabilities for determining R_pre(s)
        probs = torch.softmax(z, dim=-1)

        # Step 2: Determine the pre-selection set R_pre(s)
        if self.k_pre is not None:
            mask = self._get_topk_mask(probs, self.k_pre)
        else:  # self.p_pre is not None
            mask = self._get_nucleus_mask(probs, self.p_pre)

        # Step 3: Compute S_R and S_{R,tau}
        # For numerical stability, compute in log space where possible
        # S_R = sum_{b in R_pre(s)} exp(z_b)
        # S_{R,tau} = sum_{b in R_pre(s)} exp(z_b / tau_pre)

        # Mask out tokens not in R_pre(s) with -inf for sum computation
        z_masked = z.clone()
        z_masked[~mask] = float('-inf')

        z_scaled_masked = z.clone() / self.tau_pre
        z_scaled_masked[~mask] = float('-inf')

        # Use logsumexp for numerical stability
        log_S_R = torch.logsumexp(z_masked, dim=-1, keepdim=True)  # log(S_R)
        log_S_R_tau = torch.logsumexp(z_scaled_masked, dim=-1, keepdim=True)  # log(S_{R,tau})

        # Correction term: log(S_R / S_{R,tau}) = log(S_R) - log(S_{R,tau})
        correction = log_S_R - log_S_R_tau

        # Step 4: Construct pre-reshaped logits
        # z_hat_a = z_a / tau_pre + correction,  if a in R_pre(s)
        # z_hat_a = z_a,                          if a not in R_pre(s)
        z_hat = torch.where(
            mask,
            z / self.tau_pre + correction,
            z
        )

        # Restore original shape if input was 1D
        if len(original_shape) == 1:
            z_hat = z_hat.squeeze(0)

        return z_hat

    def _get_topk_mask(self, probs: torch.Tensor, k: int) -> torch.Tensor:
        """
        Get a boolean mask for the top-k tokens.

        Args:
            probs: Probability distribution, shape (batch_size, vocab_size).
            k: Number of top tokens to select.

        Returns:
            Boolean mask of shape (batch_size, vocab_size).
        """
        batch_size, vocab_size = probs.shape
        k = min(k, vocab_size)

        # Get indices of top-k tokens
        _, top_indices = torch.topk(probs, k, dim=-1)  # (batch_size, k)

        # Create mask
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask.scatter_(-1, top_indices, True)

        return mask

    def _get_nucleus_mask(self, probs: torch.Tensor, p: float) -> torch.Tensor:
        """
        Get a boolean mask for the nucleus (top-p) tokens.

        Args:
            probs: Probability distribution, shape (batch_size, vocab_size).
            p: Cumulative probability threshold.

        Returns:
            Boolean mask of shape (batch_size, vocab_size).
        """
        # Sort probabilities in descending order
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

        # Compute cumulative probabilities
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

        # Find cutoff: include tokens until cumsum >= p
        # We want the smallest set, so we include the token that pushes us over p
        sorted_mask = cumsum_probs <= p
        # Shift right by 1 to include the boundary token
        sorted_mask = torch.cat([
            torch.ones_like(sorted_mask[..., :1]),  # Always include the top token
            sorted_mask[..., :-1]
        ], dim=-1)

        # Scatter back to original order
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask.scatter_(-1, sorted_indices, sorted_mask)

        return mask

    def __repr__(self) -> str:
        if self.p_pre is not None:
            return f"PreReshapingLogitsProcessor(p_pre={self.p_pre}, tau_pre={self.tau_pre})"
        elif self.k_pre is not None:
            return f"PreReshapingLogitsProcessor(k_pre={self.k_pre}, tau_pre={self.tau_pre})"
        else:
            return f"PreReshapingLogitsProcessor(disabled)"

    def apply_batch(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply pre-reshaping to a batch of logits (for vLLM V1 integration).

        Args:
            logits: Logits tensor of shape (num_tokens, vocab_size).

        Returns:
            Pre-reshaped logits with the same shape.
        """
        if not self.enabled:
            return logits

        # logits is 2D: (num_tokens, vocab_size)
        z = logits

        # Step 1: Compute original probabilities for determining R_pre(s)
        probs = torch.softmax(z, dim=-1)

        # Step 2: Determine the pre-selection set R_pre(s)
        if self.k_pre is not None:
            mask = self._get_topk_mask(probs, self.k_pre)
        else:  # self.p_pre is not None
            mask = self._get_nucleus_mask(probs, self.p_pre)

        # Step 3: Compute S_R and S_{R,tau} using logsumexp for numerical stability
        z_masked = z.clone()
        z_masked[~mask] = float('-inf')

        z_scaled_masked = z.clone() / self.tau_pre
        z_scaled_masked[~mask] = float('-inf')

        log_S_R = torch.logsumexp(z_masked, dim=-1, keepdim=True)
        log_S_R_tau = torch.logsumexp(z_scaled_masked, dim=-1, keepdim=True)

        correction = log_S_R - log_S_R_tau

        # Step 4: Construct pre-reshaped logits
        z_hat = torch.where(
            mask,
            z / self.tau_pre + correction,
            z
        )

        return z_hat


def create_pre_reshaping_processor(
    config,
) -> Optional[PreReshapingLogitsProcessor]:
    """
    Factory function to create a PreReshapingLogitsProcessor from config.

    Args:
        config: Configuration object with optional pre_reshaping settings:
            - pre_reshaping.enabled: bool, whether to enable pre-reshaping
            - pre_reshaping.mode: str, 'nucleus' or 'topk'
            - pre_reshaping.p_pre: float, nucleus threshold (for mode='nucleus')
            - pre_reshaping.k_pre: int, top-k count (for mode='topk')
            - pre_reshaping.tau_pre: float, temperature parameter

    Returns:
        PreReshapingLogitsProcessor instance or None if not enabled.
    """
    pre_reshaping_config = getattr(config, 'pre_reshaping', None)
    if pre_reshaping_config is None:
        return None

    enabled = getattr(pre_reshaping_config, 'enabled', False)
    if not enabled:
        return None

    mode = getattr(pre_reshaping_config, 'mode', 'nucleus')
    tau_pre = getattr(pre_reshaping_config, 'tau_pre', 1.0)

    if mode == 'nucleus':
        p_pre = getattr(pre_reshaping_config, 'p_pre', 0.9)
        return PreReshapingLogitsProcessor(p_pre=p_pre, tau_pre=tau_pre)
    elif mode == 'topk':
        k_pre = getattr(pre_reshaping_config, 'k_pre', 50)
        return PreReshapingLogitsProcessor(k_pre=k_pre, tau_pre=tau_pre)
    else:
        raise ValueError(f"Unknown pre_reshaping mode: {mode}. Expected 'nucleus' or 'topk'.")


# Global variable to store the pre-reshaping processor for monkey-patching
_GLOBAL_PRE_RESHAPING_PROCESSOR: Optional[PreReshapingLogitsProcessor] = None


def set_global_pre_reshaping_processor(processor: Optional[PreReshapingLogitsProcessor]):
    """Set the global pre-reshaping processor for vLLM V1 monkey-patching."""
    global _GLOBAL_PRE_RESHAPING_PROCESSOR
    _GLOBAL_PRE_RESHAPING_PROCESSOR = processor


def get_global_pre_reshaping_processor() -> Optional[PreReshapingLogitsProcessor]:
    """Get the global pre-reshaping processor."""
    return _GLOBAL_PRE_RESHAPING_PROCESSOR


def patch_vllm_v1_sampler():
    """
    Monkey-patch vLLM V1 Sampler to support pre-reshaping.

    This is necessary because vLLM V1 does not support per-request
    user-provided logits processors via SamplingParams.

    The patch injects pre-reshaping into the Sampler.forward method,
    applying it to logits before any other processing.
    """
    try:
        from vllm.v1.sample.sampler import Sampler
    except ImportError:
        # vLLM V1 not available, skip patching
        print("vLLM V1 Sampler not found, skipping pre-reshaping patch")
        return False

    # Check if already patched
    if hasattr(Sampler, '_original_forward_pre_reshaping'):
        print("vLLM V1 Sampler already patched for pre-reshaping")
        return True

    # Store original forward method
    original_forward = Sampler.forward

    def patched_forward(self, logits: torch.Tensor, sampling_metadata):
        """Patched forward method that applies pre-reshaping before sampling."""
        processor = get_global_pre_reshaping_processor()
        if processor is not None and processor.enabled:
            # Apply pre-reshaping to logits
            # Note: logits shape is (num_tokens, vocab_size)
            logits = processor.apply_batch(logits)

        return original_forward(self, logits, sampling_metadata)

    # Apply the patch
    Sampler._original_forward_pre_reshaping = original_forward
    Sampler.forward = patched_forward

    print("Successfully patched vLLM V1 Sampler for pre-reshaping support")
    return True


def unpatch_vllm_v1_sampler():
    """Remove the pre-reshaping monkey-patch from vLLM V1 Sampler."""
    try:
        from vllm.v1.sample.sampler import Sampler
    except ImportError:
        return

    if hasattr(Sampler, '_original_forward_pre_reshaping'):
        Sampler.forward = Sampler._original_forward_pre_reshaping
        delattr(Sampler, '_original_forward_pre_reshaping')
        print("Removed vLLM V1 Sampler pre-reshaping patch")
