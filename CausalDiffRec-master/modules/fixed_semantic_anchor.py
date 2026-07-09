"""
Fixed LLM-derived semantic anchors (replaces learned SemanticAnchorExtractor).

Phase 2 of the causal diffusion framework: LLM provides fixed semantic anchors
via Chain-of-Thought causal reasoning (Phase 1 preprocessing). These anchors
are immutable during training, ensuring the diffusion model aligns with real
external knowledge rather than self-learned patterns.
"""

import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp


class FixedSemanticAnchor(nn.Module):
    """
    Provides fixed LLM-derived semantic anchors during training.

    Anchors are stored as a frozen buffer (not updated by gradient descent).
    A learnable projection layer maps anchors to the DNN condition space,
    allowing the model to adapt HOW knowledge is injected without changing
    the knowledge itself.

    Replaces: SemanticAnchorExtractor (learned GCN) + sem_proj (nn.Linear)
    """

    def __init__(self, anchors, sem_proj_dim=8):
        """
        Args:
            anchors: [N, semantic_dim] precomputed fixed anchor vectors
            sem_proj_dim: target dimension for DNN conditioning
        """
        super().__init__()
        self.register_buffer('anchors', anchors)
        self.sem_proj = nn.Linear(anchors.shape[-1], sem_proj_dim)

    def forward(self, node_ids=None):
        """
        Returns projected semantic anchors for DNN conditioning.

        Args:
            node_ids: optional [M] indices; if None, returns all N nodes
        Returns:
            [M, sem_proj_dim] or [N, sem_proj_dim] tensor
        """
        if node_ids is None:
            z_sem = self.anchors
        else:
            z_sem = self.anchors[node_ids]
        return self.sem_proj(z_sem)

    def get_raw_anchors(self, node_ids=None):
        """
        Return raw (unprojected) anchors for semantic consistency loss.
        These are the frozen LLM knowledge vectors, not the projected ones.
        """
        if node_ids is None:
            return self.anchors
        return self.anchors[node_ids]


class EdgeScoreProvider:
    """
    Provides LLM-guided edge reliability scores for the Generator.

    Wraps a sparse CSR matrix of precomputed user-item edge scores
    and provides fast batched lookup during graph perturbation.
    """

    def __init__(self, edge_score_matrix, device='cpu'):
        """
        Args:
            edge_score_matrix: scipy.sparse.csr_matrix [num_users, num_items]
                               with values in [0, 1]
            device: target device for returned tensors
        """
        self.scores = edge_score_matrix
        self.device = device

    def get_edge_scores(self, src, dst, num_users):
        """Vectorized sparse lookup for LLM reliability scores."""
        item_indices = dst - num_users
        src_cpu = src.cpu().numpy().astype(np.int64)
        dst_cpu = item_indices.cpu().numpy().astype(np.int64)

        valid = (0 <= src_cpu) & (src_cpu < self.scores.shape[0]) & \
                (0 <= dst_cpu) & (dst_cpu < self.scores.shape[1])

        scores = np.zeros(len(src_cpu), dtype=np.float32)
        valid_indices = np.where(valid)[0]
        if len(valid_indices) > 0:
            scores[valid_indices] = self.scores[
                src_cpu[valid_indices], dst_cpu[valid_indices]
            ].A1

        return torch.tensor(scores, device=self.device)


def load_edge_scores(path):
    """Load edge score matrix from .npz file (sparse CSR)."""
    loaded = sp.load_npz(path)
    return loaded


def save_edge_scores(scores, path):
    """Save edge score matrix to .npz file."""
    sp.save_npz(path, scores)


def load_semantic_anchors(path):
    """Load precomputed semantic anchors from .pt file."""
    return torch.load(path)


def save_semantic_anchors(anchors, path):
    """Save semantic anchors to .pt file."""
    torch.save(anchors, path)
