"""
Data loader for MATH rollouts from HuggingFace.

Loads CoT traces and chunk importance scores for thought anchor analysis.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from datasets import load_dataset
import numpy as np


@dataclass
class RolloutData:
    """Container for rollout data from a single problem."""
    problem_idx: str
    problem_text: str
    gt_answer: str
    base_solution: str  # The original CoT trace
    chunks: List[str]  # Split sentences/chunks
    chunk_ranges: List[Tuple[int, int]]  # Character ranges
    rollouts: List[Dict]  # All rollouts with answers
    chunks_labeled: Optional[List[Dict]] = None  # Importance scores if available


def load_math_rollouts_hf(
    max_problems: Optional[int] = None,
    model: str = "deepseek-r1-distill-llama-8b",
    base_solution_type: str = "correct_base_solution",
) -> Dict[str, RolloutData]:
    """
    Load MATH rollouts from HuggingFace dataset using streaming mode.

    The dataset stores files as JSON strings organized by:
    {model}/temperature_0.6_top_p_0.95/{base_solution_type}/{problem_idx}/
        - base_solution.json
        - chunks.json
        - chunks_labeled.json
        - problem.json
        - solutions.json (multiple, in chunk_N subdirs)

    Args:
        max_problems: Maximum number of problems to load
        model: Model name (e.g., "deepseek-r1-distill-llama-8b")
        base_solution_type: "correct_base_solution" or "incorrect_base_solution"

    Returns:
        Dict mapping problem_idx to RolloutData
    """
    print(f"Loading math-rollouts dataset from HuggingFace (streaming)...")

    dataset = load_dataset("uzaymacar/math-rollouts", streaming=True)
    data = dataset['default']

    # Collect files by problem
    problems_data: Dict[str, Dict] = {}
    target_prefix = f"{model}/temperature_0.6_top_p_0.95/{base_solution_type}/"

    problem_count = 0
    for item in data:
        path = item['path']

        # Filter to target model/settings/base_type
        if not path.startswith(target_prefix):
            continue

        # Parse path: model/settings/base_type/problem_idx/...
        rel_path = path[len(target_prefix):]
        parts = rel_path.split('/')

        if len(parts) < 2:
            continue

        problem_idx = parts[0]

        # Initialize problem data dict
        if problem_idx not in problems_data:
            if max_problems and problem_count >= max_problems:
                continue
            problems_data[problem_idx] = {
                'problem_text': '',
                'gt_answer': '',
                'base_solution': '',
                'chunks': [],
                'rollouts': [],
                'chunks_labeled': None,
            }
            problem_count += 1

        # Parse file content
        filename = item['filename']
        try:
            content = json.loads(item['content'])
        except:
            continue

        if filename == 'problem.json':
            problems_data[problem_idx]['problem_text'] = content.get('problem', '')
            problems_data[problem_idx]['gt_answer'] = content.get('gt_answer', '')

        elif filename == 'base_solution.json':
            problems_data[problem_idx]['base_solution'] = content.get('solution', content.get('full_cot', ''))

        elif filename == 'chunks.json':
            problems_data[problem_idx]['chunks'] = content.get('chunks', [])

        elif filename == 'chunks_labeled.json':
            problems_data[problem_idx]['chunks_labeled'] = content

        elif filename == 'solutions.json':
            # Rollout solutions from chunk subdirs
            solutions = content if isinstance(content, list) else [content]
            problems_data[problem_idx]['rollouts'].extend(solutions)

        # Check if we have enough problems
        if max_problems and problem_count >= max_problems:
            # Continue iterating to collect all files for these problems
            # but don't add new problems
            all_complete = all(
                p['problem_text'] and p['base_solution'] and p['chunks'] and p['rollouts']
                for p in problems_data.values()
            )
            if all_complete and len(problems_data) >= max_problems:
                break

    # Convert to RolloutData
    results = {}
    for problem_idx, pdata in problems_data.items():
        results[problem_idx] = RolloutData(
            problem_idx=problem_idx,
            problem_text=pdata['problem_text'],
            gt_answer=pdata['gt_answer'],
            base_solution=pdata['base_solution'],
            chunks=pdata['chunks'],
            chunk_ranges=[],  # Would need to compute from chunks
            rollouts=pdata['rollouts'],
            chunks_labeled=pdata['chunks_labeled'],
        )

    print(f"Loaded {len(results)} problems")
    return results


def load_selected_problems(
    path: str = "thought-anchors/selected_problems.json"
) -> List[Dict]:
    """
    Load the curated set of selected problems.

    These are ~100 MATH problems with 25%-75% accuracy,
    pre-selected for thought anchor analysis.
    """
    with open(path) as f:
        return json.load(f)


def load_local_rollouts(
    base_path: str,
    problem_idx: str,
) -> Optional[RolloutData]:
    """
    Load rollouts from local directory structure.

    Expected structure:
        {base_path}/problem_{idx}/
            - problem.json
            - chunks.json
            - chunks_labeled.json (if analyzed)
            - chunk_0/rollouts.json
            - chunk_1/rollouts.json
            ...
    """
    problem_dir = Path(base_path) / f"problem_{problem_idx}"

    if not problem_dir.exists():
        return None

    # Load problem
    problem_file = problem_dir / "problem.json"
    if problem_file.exists():
        with open(problem_file) as f:
            problem_data = json.load(f)
    else:
        problem_data = {}

    # Load chunks
    chunks_file = problem_dir / "chunks.json"
    if chunks_file.exists():
        with open(chunks_file) as f:
            chunks_data = json.load(f)
        chunks = chunks_data.get('chunks', [])
        chunk_ranges = chunks_data.get('chunk_ranges', [])
    else:
        chunks = []
        chunk_ranges = []

    # Load labeled chunks (importance scores)
    labeled_file = problem_dir / "chunks_labeled.json"
    if labeled_file.exists():
        with open(labeled_file) as f:
            chunks_labeled = json.load(f)
    else:
        chunks_labeled = None

    # Load rollouts from each chunk directory
    rollouts = []
    chunk_idx = 0
    while True:
        chunk_dir = problem_dir / f"chunk_{chunk_idx}"
        rollout_file = chunk_dir / "rollouts.json"
        if not rollout_file.exists():
            break

        with open(rollout_file) as f:
            chunk_rollouts = json.load(f)

        for r in chunk_rollouts:
            r['from_chunk'] = chunk_idx
        rollouts.extend(chunk_rollouts)
        chunk_idx += 1

    return RolloutData(
        problem_idx=problem_idx,
        problem_text=problem_data.get('problem', ''),
        gt_answer=problem_data.get('gt_answer', ''),
        base_solution=problem_data.get('base_solution', ''),
        chunks=chunks,
        chunk_ranges=chunk_ranges,
        rollouts=rollouts,
        chunks_labeled=chunks_labeled,
    )


def identify_thought_anchors(
    chunks_labeled: List[Dict],
    metric: str = "counterfactual_importance_kl",
    threshold_percentile: float = 90.0,
) -> List[int]:
    """
    Identify high-importance chunks (thought anchors).

    Args:
        chunks_labeled: List of chunk dicts with importance scores
        metric: Which importance metric to use
        threshold_percentile: Percentile threshold for anchor selection

    Returns:
        List of chunk indices identified as anchors
    """
    if not chunks_labeled:
        return []

    # Extract importance scores
    scores = []
    for chunk in chunks_labeled:
        score = chunk.get(metric, 0.0)
        if score is None:
            score = 0.0
        scores.append(score)

    if not scores:
        return []

    # Find threshold
    threshold = np.percentile(scores, threshold_percentile)

    # Return indices above threshold
    anchors = [i for i, score in enumerate(scores) if score >= threshold]

    return anchors


def get_rollout_variants(
    rollout_data: RolloutData,
    from_chunk: Optional[int] = None,
    correct_only: bool = False,
    max_variants: Optional[int] = None,
) -> List[Dict]:
    """
    Get rollout variants, optionally filtered.

    Args:
        rollout_data: The RolloutData to extract from
        from_chunk: Only get rollouts that diverge from this chunk
        correct_only: Only include rollouts with correct answers
        max_variants: Maximum number of variants to return

    Returns:
        List of rollout dicts
    """
    variants = rollout_data.rollouts

    if from_chunk is not None:
        variants = [r for r in variants if r.get('from_chunk') == from_chunk]

    if correct_only:
        variants = [r for r in variants if r.get('is_correct', False)]

    if max_variants and len(variants) > max_variants:
        variants = variants[:max_variants]

    return variants
