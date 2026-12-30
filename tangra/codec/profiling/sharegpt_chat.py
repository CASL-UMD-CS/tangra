# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
"""
ShareGPT samples rendered through each model's chat template.

Dump: anon8231489123/ShareGPT_Vicuna_unfiltered, file ShareGPT_V3_unfiltered_cleaned_split.json
(94,145 conversations, HTML-cleaned; the file used by vLLM's serving benchmarks). RyokoAI/
ShareGPT52K was not used: its assistant turns keep the scraped HTML markup.
Roles: human → user, gpt/chatgpt/bing → assistant, system → system; empty turns dropped.
A conversation is used if it has at least one user and one assistant turn and is at least
MIN_TOKENS tokens after templating; it is then truncated to max_length. Conversations are
visited in a seeded random order (seed 0), so the sample set is fixed and reproducible.

Templates:
  qwen      the tokenizer's own chat_template (ChatML with default system prompt)
  deepseek  deepseek-moe-16b-base ships no chat_template; the template of its chat variant
            (deepseek-moe-16b-chat) is used: BOS, 'User: {x}\\n\\n', 'Assistant: {y}<eos>'
Loss is computed over all tokens, like wikitext and gsm8k (no assistant-only masking).
"""

import os
import numpy as np

DUMP = "anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json"
MIN_TOKENS = 128
DEEPSEEK_CHAT_TEMPLATE = (
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\n\n' }}"
    "{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + eos_token }}"
    "{% elif message['role'] == 'system' %}{{ message['content'] + '\n\n' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}")
ROLE = {"human": "user", "gpt": "assistant", "chatgpt": "assistant", "bing": "assistant", "system": "system"}


def load_sharegpt_chat(tokenizer, model_key, num_samples, max_length=512, seed=0):
    """Returns (samples, info). samples: list of {'input_ids': LongTensor (1, L)}."""
    import json
    import torch
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json",
                           repo_type="dataset", local_files_only=True)
    ds = json.load(open(path))
    template = tokenizer.chat_template if model_key != "deepseek" else DEEPSEEK_CHAT_TEMPLATE
    order = np.random.default_rng(seed).permutation(len(ds))
    samples, used, lengths, turns = [], [], [], []
    for i in order:
        msgs = [{"role": ROLE[t["from"]], "content": t["value"]}
                for t in ds[int(i)].get("conversations", [])
                if isinstance(t, dict) and t.get("from") in ROLE
                and isinstance(t.get("value"), str) and t["value"].strip()]
        roles = {m["role"] for m in msgs}
        if not {"user", "assistant"} <= roles:
            continue
        text = tokenizer.apply_chat_template(msgs, chat_template=template, tokenize=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < MIN_TOKENS:
            continue
        samples.append({"input_ids": torch.tensor([ids[:max_length]])})
        used.append(int(i)); lengths.append(min(len(ids), max_length)); turns.append(len(msgs))
        if len(samples) >= num_samples:
            break
    info = {"dump": DUMP, "seed": seed, "min_tokens_after_template": MIN_TOKENS,
            "max_length": max_length, "template": "tokenizer chat_template" if model_key != "deepseek"
            else "deepseek-moe-16b-chat template (base model ships none)",
            "loss_tokens": "all tokens (no assistant masking)", "dataset_indices": used,
            "tokens_mean": float(np.mean(lengths)), "frac_truncated": float(np.mean(np.array(lengths) == max_length)),
            "turns_median": float(np.median(turns))}
    return samples, info
