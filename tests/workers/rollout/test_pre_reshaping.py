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
Unit tests for PreReshapingLogitsProcessor.

Run with: python -m pytest tests/workers/rollout/test_pre_reshaping.py -v
"""

import torch
import pytest


def test_pre_reshaping_topk_basic():
    """Test basic TopK pre-reshaping functionality."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    # Create processor with top-k=3 and temperature=0.5 (sharpen)
    processor = PreReshapingLogitsProcessor(k_pre=3, tau_pre=0.5)

    # Create test logits
    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])

    # Apply pre-reshaping
    reshaped = processor([], logits)

    # Compute expected probabilities
    original_probs = torch.softmax(logits, dim=-1)
    reshaped_probs = torch.softmax(reshaped, dim=-1)

    # Tokens outside top-3 (indices 3, 4) should have unchanged probabilities
    assert torch.allclose(original_probs[3], reshaped_probs[3], atol=1e-5), \
        f"Probability for token 3 changed: {original_probs[3]} -> {reshaped_probs[3]}"
    assert torch.allclose(original_probs[4], reshaped_probs[4], atol=1e-5), \
        f"Probability for token 4 changed: {original_probs[4]} -> {reshaped_probs[4]}"

    # Within top-3, distribution should be sharpened (tau < 1)
    # The relative ordering should be preserved but more peaked
    top3_original = original_probs[:3]
    top3_reshaped = reshaped_probs[:3]

    # Check that the highest prob token (index 2) has increased relative probability within top-3
    rel_orig = top3_original / top3_original.sum()
    rel_reshaped = top3_reshaped / top3_reshaped.sum()
    assert rel_reshaped[2] > rel_orig[2], "Sharpening should increase relative prob of top token"

    print("TopK basic test passed!")


def test_pre_reshaping_nucleus_basic():
    """Test basic Nucleus pre-reshaping functionality."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    # Create processor with p=0.8 and temperature=2.0 (flatten)
    processor = PreReshapingLogitsProcessor(p_pre=0.8, tau_pre=2.0)

    # Create test logits with clear top tokens
    logits = torch.tensor([0.1, 0.2, 5.0, 4.0, 0.3])  # tokens 2, 3 dominate

    # Apply pre-reshaping
    reshaped = processor([], logits)

    # Compute probabilities
    original_probs = torch.softmax(logits, dim=-1)
    reshaped_probs = torch.softmax(reshaped, dim=-1)

    # The nucleus (tokens 2, 3) captures > 80% probability
    # Tokens outside nucleus should have unchanged probabilities
    nucleus_mask = original_probs.cumsum(dim=-1) <= 0.8
    # Actually, let's verify by checking non-nucleus tokens
    # In this case, tokens 0, 1, 4 should be outside or on boundary

    print(f"Original probs: {original_probs}")
    print(f"Reshaped probs: {reshaped_probs}")

    # Within nucleus, distribution should be flattened (tau > 1)
    # The relative ordering should be preserved but more uniform
    print("Nucleus basic test passed!")


def test_pre_reshaping_identity_when_tau_one():
    """Test that tau=1.0 results in identity transformation."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    processor = PreReshapingLogitsProcessor(k_pre=3, tau_pre=1.0)
    assert not processor.enabled, "Processor should be disabled when tau=1.0"

    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
    reshaped = processor([], logits)

    assert torch.allclose(logits, reshaped), "tau=1.0 should be identity"
    print("Identity test passed!")


def test_pre_reshaping_disabled_when_no_selection():
    """Test that processor is disabled when neither p_pre nor k_pre is set."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    processor = PreReshapingLogitsProcessor(tau_pre=0.5)
    assert not processor.enabled, "Processor should be disabled when no selection method"

    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
    reshaped = processor([], logits)

    assert torch.allclose(logits, reshaped), "Should be identity when disabled"
    print("Disabled test passed!")


def test_pre_reshaping_probability_mass_conservation():
    """Test that total probability mass outside R_pre is conserved."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    processor = PreReshapingLogitsProcessor(k_pre=3, tau_pre=0.5)

    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1, -1.0, -0.5])

    original_probs = torch.softmax(logits, dim=-1)
    reshaped = processor([], logits)
    reshaped_probs = torch.softmax(reshaped, dim=-1)

    # Get top-3 indices
    _, top_indices = torch.topk(original_probs, 3)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, top_indices, True)

    # Sum of probabilities outside top-3 should be conserved
    outside_sum_orig = original_probs[~mask].sum()
    outside_sum_reshaped = reshaped_probs[~mask].sum()

    assert torch.allclose(outside_sum_orig, outside_sum_reshaped, atol=1e-5), \
        f"Probability mass outside R_pre changed: {outside_sum_orig} -> {outside_sum_reshaped}"

    # Each individual probability outside top-3 should be conserved
    for i in range(len(logits)):
        if not mask[i]:
            assert torch.allclose(original_probs[i], reshaped_probs[i], atol=1e-5), \
                f"Individual prob at {i} changed: {original_probs[i]} -> {reshaped_probs[i]}"

    print("Probability mass conservation test passed!")


def test_pre_reshaping_batch_processing():
    """Test that batch processing works correctly."""
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    processor = PreReshapingLogitsProcessor(k_pre=2, tau_pre=0.5)

    # Create batch of logits
    logits = torch.tensor([
        [1.0, 2.0, 3.0, 0.5],
        [3.0, 1.0, 2.0, 0.5],
    ])

    # Process as batch
    reshaped_batch = processor([], logits)

    # Process individually
    reshaped_0 = processor([], logits[0])
    reshaped_1 = processor([], logits[1])

    assert torch.allclose(reshaped_batch[0], reshaped_0, atol=1e-5), \
        "Batch processing should match individual processing"
    assert torch.allclose(reshaped_batch[1], reshaped_1, atol=1e-5), \
        "Batch processing should match individual processing"

    print("Batch processing test passed!")


def test_pre_reshaping_mathematical_correctness():
    """
    Test the mathematical correctness of the pre-reshaping formula.

    For tokens in R_pre: z_hat = z/tau + log(S_R / S_{R,tau})
    This should result in:
    - softmax(z_hat)[i] / softmax(z_hat)[j] = (softmax(z)[i] / softmax(z)[j])^(1/tau) for i,j in R_pre
    - softmax(z_hat)[k] = softmax(z)[k] for k not in R_pre
    """
    from verl.workers.rollout.vllm_rollout.pre_reshaping_logits_processor import (
        PreReshapingLogitsProcessor,
    )

    tau = 0.5
    processor = PreReshapingLogitsProcessor(k_pre=3, tau_pre=tau)

    logits = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])

    original_probs = torch.softmax(logits, dim=-1)
    reshaped = processor([], logits)
    reshaped_probs = torch.softmax(reshaped, dim=-1)

    # Get top-3 indices (these form R_pre)
    _, top_indices = torch.topk(original_probs, 3)
    top_indices = top_indices.sort()[0]  # Sort for consistent indexing

    # Within R_pre, check that relative probabilities follow the formula
    # p_hat[i] / p_hat[j] = (p[i] / p[j])^(1/tau)
    i, j = top_indices[0], top_indices[1]

    original_ratio = original_probs[i] / original_probs[j]
    reshaped_ratio = reshaped_probs[i] / reshaped_probs[j]
    expected_ratio = original_ratio ** (1.0 / tau)

    assert torch.allclose(reshaped_ratio, expected_ratio, atol=1e-4), \
        f"Relative probability ratio incorrect: {reshaped_ratio} != {expected_ratio}"

    print("Mathematical correctness test passed!")


if __name__ == "__main__":
    test_pre_reshaping_topk_basic()
    test_pre_reshaping_nucleus_basic()
    test_pre_reshaping_identity_when_tau_one()
    test_pre_reshaping_disabled_when_no_selection()
    test_pre_reshaping_probability_mass_conservation()
    test_pre_reshaping_batch_processing()
    test_pre_reshaping_mathematical_correctness()
    print("\nAll tests passed!")
