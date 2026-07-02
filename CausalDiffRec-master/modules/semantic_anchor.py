import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SemanticAnchorExtractor(nn.Module):
    """
    Extract semantic anchor points from node features, causal weights, and graph structure.

    Input:
        feats:          [N, in_dim]       node features
        edge_index:     [2, E]            graph edges
        causal_weights: [N]               per-node causal importance (0~1)

    Output:
        z_semantic:     [N, out_dim]      L2-normalized semantic anchors
    """

    def __init__(self, in_dim, hidden_dim, out_dim, device, dropout=0.3):
        super(SemanticAnchorExtractor, self).__init__()
        self.device = device

        # Single-layer GCN (learned lesson: deep GCN harms generalization)
        self.gc = GCNConv(in_dim + 1, hidden_dim)
        self.proj = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feats, edge_index, causal_weights):
        # Augment node features with causal weight as extra channel
        cw = causal_weights.to(self.device).unsqueeze(-1)  # [N, 1]
        aug_feats = torch.cat([feats, cw], dim=-1)           # [N, in_dim + 1]

        # Single GCN pass with ReLU
        h = F.relu(self.gc(aug_feats, edge_index))
        h = self.dropout(h)

        # Project to output dimension and L2 normalize
        z_semantic = self.proj(h)
        z_semantic = F.normalize(z_semantic, p=2, dim=-1)

        return z_semantic


def compute_causal_weights(z_list, temperature=1.0):
    """
    Compute per-node causal weights from multi-environment latent variance.

    Args:
        z_list: list of z tensors [N, d] from K environments
        temperature: softmax temperature for weight sharpness

    Returns:
        causal_weights: [N] in range (0, 1], higher = more causally stable
    """
    z_stack = torch.stack(z_list, dim=0)        # [K, N, d]
    z_mean = z_stack.mean(dim=0)                 # [N, d]
    per_node_var = ((z_stack - z_mean) ** 2).sum(dim=-1).mean(dim=0)  # [N]
    causal_weights = torch.exp(-per_node_var / temperature)            # [N]
    return causal_weights


class CausalWeightEMA:
    """
    Exponential moving average tracker for causal weights across epochs.
    Solves the chicken-and-egg problem: causal_weights needed for DNN
    conditioning, but derived from multi-env z variance.
    """

    def __init__(self, num_nodes, momentum=0.8, device='cpu'):
        self.value = torch.ones(num_nodes, device=device)
        self.momentum = momentum

    def update(self, new_weights):
        self.value = self.momentum * self.value + (1 - self.momentum) * new_weights.to(self.value.device)

    def get(self):
        return self.value.clone()
