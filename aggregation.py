"""
aggregation.py — Token aggregation strategy and feature extraction
               (student-implemented).

Converts per-token, per-layer hidden states from the extraction loop in
``solution.py`` into flat feature vectors for the probe classifier.

Two stages can be customised independently:

  1. ``aggregate`` — select layers and token positions, pool into a vector.
  2. ``extract_geometric_features`` — optional hand-crafted features
     (enabled by setting ``USE_GEOMETRIC = True`` in ``solution.py``).

Both stages are combined by ``aggregation_and_feature_extraction``, the
single entry point called from the notebook.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-token hidden states into a single feature vector.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
                        Layer index 0 is the token embedding; index -1 is the
                        final transformer layer.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D feature tensor of shape ``(hidden_dim,)`` or
        ``(k * hidden_dim,)`` if multiple layers are concatenated.

    Student task:
        Replace or extend the skeleton below with alternative layer selection,
        token pooling (mean, max, weighted), or multi-layer fusion strategies.
    """
    valid_positions = attention_mask.to(device=hidden_states.device).bool()
    valid_hidden = hidden_states[:, valid_positions, :]
    seq_len = valid_hidden.size(1)

    # Late transformer layers usually carry the cleanest semantic signal,
    # while one middle layer helps preserve intermediate uncertainty cues.
    candidate_layers = [
        hidden_states.size(0) - 1,
        hidden_states.size(0) - 2,
        hidden_states.size(0) - 4,
        hidden_states.size(0) - 8,
        max(1, hidden_states.size(0) // 2),
    ]
    selected_layers = sorted(
        {max(1, min(hidden_states.size(0) - 1, idx)) for idx in candidate_layers}
    )

    tail_window = min(16, seq_len)
    tail_hidden = valid_hidden[:, -tail_window:, :]

    pooled_vectors: list[torch.Tensor] = []
    scalar_features: list[torch.Tensor] = []

    for layer_idx in selected_layers:
        layer_hidden = valid_hidden[layer_idx]
        layer_tail = tail_hidden[layer_idx]

        pooled_vectors.extend(
            [
                layer_hidden[-1],
                layer_tail.mean(dim=0),
                layer_tail.max(dim=0).values,
                layer_hidden.mean(dim=0),
            ]
        )

        token_norms = layer_hidden.norm(dim=-1)
        scalar_features.extend(
            [
                token_norms.mean().unsqueeze(0),
                token_norms.std(unbiased=False).unsqueeze(0),
            ]
        )

    for prev_idx, next_idx in zip(selected_layers[:-1], selected_layers[1:]):
        prev_last = valid_hidden[prev_idx, -1]
        next_last = valid_hidden[next_idx, -1]
        drift = 1.0 - F.cosine_similarity(
            prev_last.unsqueeze(0), next_last.unsqueeze(0), dim=1
        )
        scalar_features.append(drift)

    scalar_features.extend(
        [
            torch.tensor(
                [float(seq_len)],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ),
            torch.tensor(
                [float(tail_window)],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ),
        ]
    )

    return torch.cat([*pooled_vectors, *scalar_features], dim=0)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract hand-crafted geometric / statistical features from hidden states.

    Called only when ``USE_GEOMETRIC = True`` in ``solution.ipynb``.  The
    returned tensor is concatenated with the output of ``aggregate``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D float tensor of shape ``(n_geometric_features,)``.  The length
        must be the same for every sample.

    Student task:
        Replace the stub below.  Possible features: layer-wise activation
        norms, inter-layer cosine similarity (representation drift), or
        sequence length.
    """
    valid_positions = attention_mask.to(device=hidden_states.device).bool()
    valid_hidden = hidden_states[:, valid_positions, :]
    seq_len = valid_hidden.size(1)
    tail_window = min(16, seq_len)
    tail_hidden = valid_hidden[:, -tail_window:, :]

    layer_means = valid_hidden.mean(dim=1)
    layer_norms = layer_means.norm(dim=-1)
    tail_norms = tail_hidden.norm(dim=-1).mean(dim=1)

    drift_features: list[torch.Tensor] = []
    for idx in range(1, valid_hidden.size(0)):
        prev_repr = layer_means[idx - 1]
        next_repr = layer_means[idx]
        drift = 1.0 - F.cosine_similarity(
            prev_repr.unsqueeze(0), next_repr.unsqueeze(0), dim=1
        )
        drift_features.append(drift)

    summary = [
        layer_norms.mean().unsqueeze(0),
        layer_norms.std(unbiased=False).unsqueeze(0),
        tail_norms.mean().unsqueeze(0),
        tail_norms.std(unbiased=False).unsqueeze(0),
        torch.tensor(
            [float(seq_len)],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ),
    ]

    return torch.cat([layer_norms, tail_norms, *drift_features, *summary], dim=0)


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Aggregate hidden states and optionally append geometric features.

    Main entry point called from ``solution.ipynb`` for each sample.
    Concatenates the output of ``aggregate`` with that of
    ``extract_geometric_features`` when ``use_geometric=True``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``
                        for a single sample.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.
        use_geometric:  Whether to append geometric features.  Controlled by
                        the ``USE_GEOMETRIC`` flag in ``solution.ipynb``.

    Returns:
        A 1-D float tensor of shape ``(feature_dim,)`` where
        ``feature_dim = hidden_dim`` (or larger for multi-layer or geometric
        concatenations).
    """
    agg_features = aggregate(hidden_states, attention_mask)

    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)

    return agg_features
