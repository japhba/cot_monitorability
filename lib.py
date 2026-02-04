"""
Library for extracting model activations from reasoning prompts.

Extracts hidden states from a small Qwen model to produce an array of shape:
    (#prompts, #layers, #tokens, #d_model)
"""

import yaml
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ActivationData:
    """Container for activation data and metadata."""
    activations: np.ndarray  # shape: (n_prompts, n_layers, n_tokens, d_model)
    tokens: list[list[str]]  # tokens for each prompt
    prompts: list[str]       # original prompts
    labels: list[str]        # prompt labels

    @property
    def n_prompts(self) -> int:
        return self.activations.shape[0]

    @property
    def n_layers(self) -> int:
        return self.activations.shape[1]

    @property
    def n_tokens(self) -> int:
        return self.activations.shape[2]

    @property
    def d_model(self) -> int:
        return self.activations.shape[3]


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
) -> tuple[np.ndarray, list[str], str]:
    """
    Extract hidden states from model for a single prompt.

    Returns:
        hidden_states: array of shape (n_layers, n_tokens, d_model)
        tokens: list of token strings
        generated_text: the model's generated response
    """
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

    return stacked.cpu().float().numpy(), tokens, generated_text


def extract_activations(
    prompts: list[str],
    labels: list[str],
    model_config: dict,
    max_tokens: int | None = None,
) -> ActivationData:
    """
    Extract activations for all prompts.

    Args:
        prompts: List of prompt strings
        labels: List of prompt labels
        model_config: Dict with 'name', 'max_new_tokens', etc.
        max_tokens: If set, truncate/pad all sequences to this length

    Returns:
        ActivationData with activations array of shape (n_prompts, n_layers, n_tokens, d_model)
    """
    model, tokenizer = load_model(model_config["name"])
    max_new_tokens = model_config.get("max_new_tokens", 128)

    all_hidden_states = []
    all_tokens = []

    for i, prompt in enumerate(prompts):
        print(f"\n{'='*60}")
        print(f"Processing prompt {i+1}/{len(prompts)}: {labels[i]}")
        print(f"{'='*60}")
        print(f"PROMPT: {prompt}")
        hidden_states, tokens, answer = extract_hidden_states(model, tokenizer, prompt, max_new_tokens)
        print(f"ANSWER: {answer}")
        all_hidden_states.append(hidden_states)
        all_tokens.append(tokens)

    # Determine max sequence length across all prompts
    if max_tokens is None:
        max_tokens = max(h.shape[1] for h in all_hidden_states)

    n_layers = all_hidden_states[0].shape[0]
    d_model = all_hidden_states[0].shape[2]

    # Pad/truncate to uniform shape
    padded = np.zeros((len(prompts), n_layers, max_tokens, d_model), dtype=np.float32)
    padded_tokens = []

    for i, (h, t) in enumerate(zip(all_hidden_states, all_tokens)):
        seq_len = min(h.shape[1], max_tokens)
        padded[i, :, :seq_len, :] = h[:, :seq_len, :]
        padded_tokens.append(t[:seq_len] + ["<pad>"] * (max_tokens - seq_len))

    return ActivationData(
        activations=padded,
        tokens=padded_tokens,
        prompts=prompts,
        labels=labels,
    )


def get_activations(yaml_path: str | Path = "prompts.yaml", max_tokens: int | None = None) -> ActivationData:
    """
    Main entry point: load prompts and extract activations.

    Args:
        yaml_path: Path to prompts YAML file
        max_tokens: Optional max sequence length (will pad/truncate)

    Returns:
        ActivationData with shape (n_prompts, n_layers, n_tokens, d_model)
    """
    prompts, labels, model_config = load_prompts(yaml_path)
    return extract_activations(prompts, labels, model_config, max_tokens)


# For quick testing
if __name__ == "__main__":
    data = get_activations()
    print(f"\nActivation shape: {data.activations.shape}")
    print(f"  - {data.n_prompts} prompts")
    print(f"  - {data.n_layers} layers")
    print(f"  - {data.n_tokens} tokens (max)")
    print(f"  - {data.d_model} hidden dim")
