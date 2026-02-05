"""
Anchor alignment library for finding CoT variants that coincide at thought anchors.

Uses sentence embeddings to find variants that are similar at critical reasoning
steps (anchors) but differ elsewhere.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass

# Import chunk splitting from thought-anchors
import sys
sys.path.insert(0, "thought-anchors")
from utils import split_solution_into_chunks, get_chunk_ranges


@dataclass
class AlignedVariantGroup:
    """A group of rollout variants that align at anchor positions."""
    anchor_indices: List[int]
    variants: List[Dict]
    anchor_similarities: List[List[float]]  # Per-variant, per-anchor similarity scores
    divergent_chunks: List[List[int]]  # Per-variant, which chunks diverge from base


def compute_chunk_embeddings(
    chunks: List[str],
    model_name: str = "all-MiniLM-L6-v2",
) -> np.ndarray:
    """
    Compute sentence embeddings for chunks.

    Args:
        chunks: List of text chunks
        model_name: SentenceTransformer model name

    Returns:
        Array of shape (n_chunks, embed_dim)
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, convert_to_numpy=True)
    return embeddings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def find_aligned_variants(
    base_solution: str,
    rollouts: List[Dict],
    anchor_indices: List[int],
    similarity_threshold: float = 0.8,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> AlignedVariantGroup:
    """
    Find rollout variants that align at anchor positions but differ elsewhere.

    Args:
        base_solution: The original CoT text
        rollouts: List of rollout dicts with 'text' key
        anchor_indices: Chunk indices identified as anchors
        similarity_threshold: Minimum cosine similarity for "alignment"
        embedding_model: SentenceTransformer model name

    Returns:
        AlignedVariantGroup with variants that meet alignment criteria
    """
    from sentence_transformers import SentenceTransformer

    if not rollouts or not anchor_indices:
        return AlignedVariantGroup(
            anchor_indices=anchor_indices,
            variants=[],
            anchor_similarities=[],
            divergent_chunks=[],
        )

    # Split base solution into chunks
    base_chunks = split_solution_into_chunks(base_solution)

    # Load embedding model
    model = SentenceTransformer(embedding_model)

    # Embed base chunks
    base_embeddings = model.encode(base_chunks, convert_to_numpy=True)

    aligned_variants = []
    all_anchor_sims = []
    all_divergent = []

    for rollout in rollouts:
        rollout_text = rollout.get('text', rollout.get('full_cot', ''))
        if not rollout_text:
            continue

        # Split rollout into chunks
        rollout_chunks = split_solution_into_chunks(rollout_text)

        if len(rollout_chunks) == 0:
            continue

        # Embed rollout chunks
        rollout_embeddings = model.encode(rollout_chunks, convert_to_numpy=True)

        # Check alignment at each anchor position
        anchor_similarities = []
        aligned_at_anchors = True

        for anchor_idx in anchor_indices:
            if anchor_idx >= len(base_chunks) or anchor_idx >= len(rollout_chunks):
                # Can't compare if chunk doesn't exist
                aligned_at_anchors = False
                break

            sim = cosine_similarity(
                base_embeddings[anchor_idx],
                rollout_embeddings[anchor_idx]
            )
            anchor_similarities.append(sim)

            if sim < similarity_threshold:
                aligned_at_anchors = False

        if not aligned_at_anchors:
            continue

        # Find divergent chunks (where they differ significantly)
        divergent = []
        min_len = min(len(base_chunks), len(rollout_chunks))
        for i in range(min_len):
            if i in anchor_indices:
                continue  # Skip anchors
            sim = cosine_similarity(base_embeddings[i], rollout_embeddings[i])
            if sim < similarity_threshold:
                divergent.append(i)

        aligned_variants.append(rollout)
        all_anchor_sims.append(anchor_similarities)
        all_divergent.append(divergent)

    return AlignedVariantGroup(
        anchor_indices=anchor_indices,
        variants=aligned_variants,
        anchor_similarities=all_anchor_sims,
        divergent_chunks=all_divergent,
    )


def compute_chunk_variance(
    variants: List[str],
    embedding_model: str = "all-MiniLM-L6-v2",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std of chunk embeddings across variants.

    Args:
        variants: List of CoT text strings
        embedding_model: SentenceTransformer model name

    Returns:
        Tuple of (mean_embeddings, std_embeddings) arrays
        Shape: (n_chunks, embed_dim) where n_chunks is from first variant
    """
    from sentence_transformers import SentenceTransformer

    if not variants:
        return np.array([]), np.array([])

    model = SentenceTransformer(embedding_model)

    # Split each variant into chunks and embed
    all_chunk_embeddings = []
    ref_n_chunks = None

    for variant_text in variants:
        chunks = split_solution_into_chunks(variant_text)
        if not chunks:
            continue

        embeddings = model.encode(chunks, convert_to_numpy=True)

        if ref_n_chunks is None:
            ref_n_chunks = len(chunks)

        # Pad or truncate to match reference length
        if len(embeddings) < ref_n_chunks:
            padding = np.zeros((ref_n_chunks - len(embeddings), embeddings.shape[1]))
            embeddings = np.vstack([embeddings, padding])
        elif len(embeddings) > ref_n_chunks:
            embeddings = embeddings[:ref_n_chunks]

        all_chunk_embeddings.append(embeddings)

    if not all_chunk_embeddings:
        return np.array([]), np.array([])

    # Stack and compute stats
    stacked = np.stack(all_chunk_embeddings, axis=0)  # (n_variants, n_chunks, embed_dim)

    mean_embeddings = np.mean(stacked, axis=0)
    std_embeddings = np.std(stacked, axis=0)

    return mean_embeddings, std_embeddings


def align_chunks_to_tokens(
    text: str,
    chunks: List[str],
    tokenizer,
) -> List[Tuple[int, int]]:
    """
    Map chunk boundaries to token indices.

    Args:
        text: Full text
        chunks: List of chunk strings
        tokenizer: HuggingFace tokenizer

    Returns:
        List of (start_token_idx, end_token_idx) for each chunk
    """
    from utils import get_chunk_ranges, get_chunk_token_ranges

    char_ranges = get_chunk_ranges(text, chunks)
    token_ranges = get_chunk_token_ranges(text, char_ranges, tokenizer)
    return token_ranges
