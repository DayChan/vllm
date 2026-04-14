# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests for ThinkingTokenBudgetLogitsProcessor with a multi-token
custom ``reasoning_end_str`` plus a distinct single-token canonical end
marker (see issue #39697).

Drives ``ThinkingTokenBudgetLogitsProcessor`` directly with a tiny duck-typed
``vllm_config`` so the tests run on a plain CPU box without a real model,
tokenizer, or platform initialization."""

from types import SimpleNamespace

import torch

from vllm.v1.sample.logits_processor import ThinkingTokenBudgetLogitsProcessor


class _MockReasoningConfig:
    """Mock reasoning config with a multi-token custom end sequence and a
    distinct single-token canonical end marker."""

    reasoning_start_token_ids = [700]
    reasoning_end_token_ids = [800, 801, 802, 803]
    reasoning_canonical_end_token_ids = [803]
    enabled = True


def _make_processor() -> ThinkingTokenBudgetLogitsProcessor:
    vllm_config = SimpleNamespace(
        reasoning_config=_MockReasoningConfig(),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    return ThinkingTokenBudgetLogitsProcessor(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        is_pin_memory=False,
    )


def _install_request(
    processor: ThinkingTokenBudgetLogitsProcessor,
    state_index: int,
    prompt_tok_ids: list[int],
    output_tok_ids: list[int],
    thinking_token_budget: int,
) -> dict:
    processor._state[state_index] = processor._init_state_entry(
        prompt_tok_ids, thinking_token_budget
    )
    processor._state[state_index]["output_tok_ids"] = output_tok_ids
    return processor._state[state_index]


def test_canonical_end_natural_exit_no_forced_injection():
    """When the model naturally emits the single-token canonical end marker
    while the configured ``reasoning_end_token_ids`` is a longer custom
    sentence, the processor must recognize the natural exit and never force
    any end-sequence tokens afterwards."""
    processor = _make_processor()
    budget = 5
    start_ids = _MockReasoningConfig.reasoning_start_token_ids
    canonical_end_ids = _MockReasoningConfig.reasoning_canonical_end_token_ids

    prompt_tok_ids = [42, *start_ids]
    output_tok_ids: list[int] = []
    state = _install_request(processor, 0, prompt_tok_ids, output_tok_ids, budget)

    natural_thinking = [9001, 9002]
    natural_content = [5001, 5002, 5003, 5004, 5005, 5006]
    for tok in natural_thinking + canonical_end_ids + natural_content:
        assert not state["in_end"], (
            "processor entered in_end mode even though the model naturally "
            "exited thinking via the canonical end marker"
        )
        output_tok_ids.append(tok)
        processor._update_think_state(state)

    assert not state["in_think"]
    assert not state["in_end"]
    assert state["end_count"] == 0


def test_canonical_end_still_forces_full_sequence_on_true_exhaustion():
    """When the model never emits the canonical end marker and the budget is
    actually exhausted, the processor must still force the full configured
    multi-token end sequence."""
    processor = _make_processor()
    budget = 4
    start_ids = _MockReasoningConfig.reasoning_start_token_ids
    end_ids = _MockReasoningConfig.reasoning_end_token_ids

    prompt_tok_ids = [42, *start_ids]
    output_tok_ids: list[int] = []
    state = _install_request(processor, 0, prompt_tok_ids, output_tok_ids, budget)

    # The deferred-check optimization means in_end may not trip on the
    # exact budget-th step; keep feeding plain tokens until it does.
    for i in range(budget * 2 + 4):
        output_tok_ids.append(7000 + i)
        processor._update_think_state(state)
        if state["in_end"]:
            break
    assert state["in_end"], "budget exhausted but processor not forcing end"

    forced: list[int] = []
    for _ in range(len(end_ids)):
        tok = end_ids[state["end_count"]]
        forced.append(tok)
        output_tok_ids.append(tok)
        processor._update_think_state(state)

    assert forced == end_ids
    assert not state["in_end"]
