"""
Library for extracting model activations from reasoning prompts.

Extracts hidden states from a small Qwen model to produce an array of shape:
    (#prompts, #layers, #tokens, #d_model)
"""

import re
import yaml
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ActivationData:
    """Container for activation data and metadata."""
    activations: np.ndarray  # shape: (n_prompts, n_seeds, n_layers, n_tokens, d_model)
    tokens: list[list[list[str]]]  # tokens for each prompt and seed
    prompts: list[str]       # original prompts
    labels: list[str]        # prompt labels
    seeds: list[int]         # seeds used

    @property
    def n_prompts(self) -> int:
        return self.activations.shape[0]

    @property
    def n_seeds(self) -> int:
        return self.activations.shape[1]

    @property
    def n_layers(self) -> int:
        return self.activations.shape[2]

    @property
    def n_tokens(self) -> int:
        return self.activations.shape[3]

    @property
    def d_model(self) -> int:
        return self.activations.shape[4]


def load_prompts(yaml_path: str | Path = "prompts.yaml") -> tuple[list[str], list[str], dict]:
    """Load prompts and model config from YAML file."""
    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    prompts = [p["prompt"] for p in config["reasoning_prompts"]]
    labels = [p["label"] for p in config["reasoning_prompts"]]
    model_config = config["model"]

    return prompts, labels, model_config


def load_model(
    model_name: str = "Qwen/Qwen2-0.5B-Instruct",
    device: str | None = None,
    dtype: torch.dtype = torch.float16,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load model and tokenizer."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading {model_name} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        output_hidden_states=True,
    )
    model.eval()

    return model, tokenizer


def extract_hidden_states(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    max_new_tokens: int = 128,
    seed: int | None = None,
) -> tuple[np.ndarray, list[str], str, int]:
    """
    Extract hidden states from model for a single prompt.

    Returns:
        hidden_states: array of shape (n_layers, n_tokens, d_model)
        tokens: list of token strings
        generated_text: the model's generated response
        input_len: token index where generation/sampling begins
    """
    # Set seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    # Format as chat message for instruct model
    messages = [{"role": "user", "content": text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            output_hidden_states=True,
            return_dict_in_generate=True,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Get full sequence (input + generated)
    full_ids = outputs.sequences[0]
    tokens = tokenizer.convert_ids_to_tokens(full_ids)

    # Decode the generated part only
    generated_ids = full_ids[input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Run forward pass on full sequence to get all hidden states
    with torch.no_grad():
        full_outputs = model(
            full_ids.unsqueeze(0),
            output_hidden_states=True,
            return_dict=True,
        )

    # hidden_states is tuple of (n_layers+1,) each of shape (batch, seq, hidden)
    # Skip layer 0 (embeddings)
    hidden_states = full_outputs.hidden_states[1:]

    # Stack to (n_layers, n_tokens, d_model)
    stacked = torch.stack(hidden_states, dim=0).squeeze(1)  # remove batch dim

    return stacked.cpu().float().numpy(), tokens, generated_text, input_len


def extract_activations(
    prompts: list[str],
    labels: list[str],
    model_config: dict,
    max_tokens: int | None = None,
    seeds: list[int] | None = None,
) -> ActivationData:
    """
    Extract activations for all prompts with multiple seeds.

    Args:
        prompts: List of prompt strings
        labels: List of prompt labels
        model_config: Dict with 'name', 'max_new_tokens', etc.
        max_tokens: If set, truncate/pad all sequences to this length
        seeds: List of seeds to use for each prompt (default: [42, 123])

    Returns:
        ActivationData with activations array of shape (n_prompts, n_seeds, n_layers, n_tokens, d_model)
    """
    if seeds is None:
        seeds = [42, 123]

    model, tokenizer = load_model(model_config["name"])
    max_new_tokens = model_config.get("max_new_tokens", 128)

    all_hidden_states = []  # list of lists: [prompt][seed]
    all_tokens = []  # list of lists: [prompt][seed]

    for i, prompt in enumerate(prompts):
        prompt_hidden_states = []
        prompt_tokens = []
        for seed_idx, seed in enumerate(seeds):
            print(f"\n{'='*60}")
            print(f"Processing prompt {i+1}/{len(prompts)}: {labels[i]} (seed {seed})")
            print(f"{'='*60}")
            print(f"PROMPT: {prompt}")
            hidden_states, tokens, answer, _input_len = extract_hidden_states(model, tokenizer, prompt, max_new_tokens, seed=seed)
            print(f"ANSWER: {answer}")
            prompt_hidden_states.append(hidden_states)
            prompt_tokens.append(tokens)
        all_hidden_states.append(prompt_hidden_states)
        all_tokens.append(prompt_tokens)

    # Determine max sequence length across all prompts and seeds
    if max_tokens is None:
        max_tokens = max(h.shape[1] for prompt_hs in all_hidden_states for h in prompt_hs)

    n_layers = all_hidden_states[0][0].shape[0]
    d_model = all_hidden_states[0][0].shape[2]
    n_seeds = len(seeds)

    # Pad/truncate to uniform shape
    padded = np.zeros((len(prompts), n_seeds, n_layers, max_tokens, d_model), dtype=np.float32)
    padded_tokens = []

    for i, (prompt_hs, prompt_ts) in enumerate(zip(all_hidden_states, all_tokens)):
        prompt_padded_tokens = []
        for j, (h, t) in enumerate(zip(prompt_hs, prompt_ts)):
            seq_len = min(h.shape[1], max_tokens)
            padded[i, j, :, :seq_len, :] = h[:, :seq_len, :]
            prompt_padded_tokens.append(t[:seq_len] + ["<pad>"] * (max_tokens - seq_len))
        padded_tokens.append(prompt_padded_tokens)

    return ActivationData(
        activations=padded,
        tokens=padded_tokens,
        prompts=prompts,
        labels=labels,
        seeds=seeds,
    )


def get_activations(
    yaml_path: str | Path = "prompts.yaml",
    max_tokens: int | None = None,
    seeds: list[int] | None = None,
) -> ActivationData:
    """
    Main entry point: load prompts and extract activations.

    Args:
        yaml_path: Path to prompts YAML file
        max_tokens: Optional max sequence length (will pad/truncate)
        seeds: List of seeds to use for generation (default: [42, 123])

    Returns:
        ActivationData with shape (n_prompts, n_seeds, n_layers, n_tokens, d_model)
    """
    prompts, labels, model_config = load_prompts(yaml_path)
    return extract_activations(prompts, labels, model_config, max_tokens, seeds=seeds)


def extract_hidden_states_for_cot(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    problem_text: str,
    cot_text: str,
) -> tuple[np.ndarray, list[str]]:
    """
    Extract hidden states for a pre-generated CoT (no generation, just forward pass).

    Args:
        model: The loaded model
        tokenizer: The tokenizer
        problem_text: The problem/prompt text
        cot_text: Pre-generated chain-of-thought text

    Returns:
        hidden_states: array of shape (n_layers, n_tokens, d_model)
        tokens: list of token strings
    """
    # Format as chat message with pre-generated assistant response
    messages = [
        {"role": "user", "content": problem_text},
        {"role": "assistant", "content": cot_text}
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False)

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    # Forward pass only (no generation)
    with torch.no_grad():
        outputs = model(
            inputs.input_ids,
            output_hidden_states=True,
            return_dict=True
        )

    # hidden_states is tuple of (n_layers+1,) each of shape (batch, seq, hidden)
    # Skip layer 0 (embeddings)
    hidden_states = outputs.hidden_states[1:]

    # Stack to (n_layers, n_tokens, d_model)
    stacked = torch.stack(hidden_states, dim=0).squeeze(1)

    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])

    return stacked.cpu().float().numpy(), tokens


def extract_cot_variant_activations(
    problem_text: str,
    cot_variants: list[str],
    model_config: dict | None = None,
    max_tokens: int | None = None,
) -> ActivationData:
    """
    Extract activations for multiple CoT variants of the same problem.

    Args:
        problem_text: The problem/prompt text
        cot_variants: List of pre-generated CoT text strings
        model_config: Optional dict with 'name' key for model
        max_tokens: If set, truncate/pad all sequences to this length

    Returns:
        ActivationData with shape (1, n_variants, n_layers, n_tokens, d_model)
        - Single prompt (the problem)
        - "seeds" dimension repurposed for variants
    """
    if model_config is None:
        model_config = {"name": "Qwen/Qwen2-0.5B-Instruct"}

    model, tokenizer = load_model(model_config["name"])

    all_hidden_states = []
    all_tokens = []

    for i, cot_text in enumerate(cot_variants):
        print(f"Processing variant {i+1}/{len(cot_variants)}...")
        hidden_states, tokens = extract_hidden_states_for_cot(
            model, tokenizer, problem_text, cot_text
        )
        all_hidden_states.append(hidden_states)
        all_tokens.append(tokens)

    # Determine max sequence length
    if max_tokens is None:
        max_tokens = max(h.shape[1] for h in all_hidden_states)

    n_layers = all_hidden_states[0].shape[0]
    d_model = all_hidden_states[0].shape[2]
    n_variants = len(cot_variants)

    # Pad/truncate to uniform shape
    # Shape: (1, n_variants, n_layers, n_tokens, d_model)
    padded = np.zeros((1, n_variants, n_layers, max_tokens, d_model), dtype=np.float32)
    padded_tokens = [[]]

    for j, (h, t) in enumerate(zip(all_hidden_states, all_tokens)):
        seq_len = min(h.shape[1], max_tokens)
        padded[0, j, :, :seq_len, :] = h[:, :seq_len, :]
        padded_tokens[0].append(t[:seq_len] + ["<pad>"] * (max_tokens - seq_len))

    return ActivationData(
        activations=padded,
        tokens=padded_tokens,
        prompts=[problem_text],
        labels=["cot_variants"],
        seeds=list(range(n_variants)),  # Use variant indices as "seeds"
    )


def generate_from_prefix(model, tokenizer, problem_text, cot_prefix, max_new_tokens=512, temperature=0.7, n_samples=1) -> list[str]:
    """
    Generate continuations from a chat-formatted prefix (problem + partial CoT).

    Returns list of `cot_prefix + generated_text` strings.
    """
    messages = [{"role": "user", "content": problem_text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    formatted += cot_prefix

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=n_samples,
            pad_token_id=tokenizer.pad_token_id,
        )
    results = []
    for i in range(n_samples):
        generated_ids = outputs[i][prompt_len:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        results.append(cot_prefix + generated_text)
    return results


def extract_yes_no(text: str) -> str | None:
    """Extract YES/NO answer from a CoT response text."""
    # Try structured patterns first: **Answer:** YES/NO, Answer: YES/NO
    m = re.search(r'\*?\*?Answer:?\*?\*?\s*(YES|NO)\b', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Fallback: last YES/NO occurrence in the text
    matches = re.findall(r'\b(YES|NO)\b', text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    return None


# For quick testing
if __name__ == "__main__":
    data = get_activations()
    print(f"\nActivation shape: {data.activations.shape}")
    print(f"  - {data.n_prompts} prompts")
    print(f"  - {data.n_layers} layers")
    print(f"  - {data.n_tokens} tokens (max)")
    print(f"  - {data.d_model} hidden dim")
