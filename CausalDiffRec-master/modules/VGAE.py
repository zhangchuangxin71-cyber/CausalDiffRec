import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class Model(nn.Module):
    def __init__(self, in_dim, hidden1_dim, hidden2_dim, device, num_nodes, num_layers=1):
        super(Model, self).__init__()
        self.device = device
        self.num_nodes = num_nodes
        self.num_layers = num_layers

        if num_layers == 1:
            self.gc1 = GCNConv(in_dim, hidden1_dim)
        elif num_layers == 3:
            self.gc1 = GCNConv(in_dim, hidden1_dim)
            self.gc2 = GCNConv(hidden1_dim, hidden1_dim)
            self.gc3 = GCNConv(hidden1_dim, hidden1_dim)
        else:
            raise ValueError(f"Unsupported num_layers: {num_layers}")

        self.mean_gc = GCNConv(hidden1_dim, hidden2_dim)
        self.log_std_gc = GCNConv(hidden1_dim, hidden2_dim)

    def encoder(self, features, edge_index):
        h = torch.relu(self.gc1(features, edge_index)).to(self.device)
        if self.num_layers == 3:
            h = torch.relu(self.gc2(h, edge_index))
            h = torch.relu(self.gc3(h, edge_index))
        self.mean = self.mean_gc(h, edge_index)
        self.log_std = self.log_std_gc(h, edge_index)

        gaussian_noise = torch.randn(self.mean.size()).to(self.device)
        sampled_z = self.mean + gaussian_noise * torch.exp(self.log_std)

        assert sampled_z.shape[0] == features.shape[0], "Shape mismatch between z and features"

        return sampled_z

    def decoder(self, z):
        adj_rec = torch.sigmoid(torch.matmul(z, z.t()))
        return adj_rec

    def decoder_edges(self, z, src, dst):
        logits = (z[src] * z[dst]).sum(dim=-1)
        return torch.sigmoid(logits)

    def decoder_edges_logits(self, z, src, dst):
        return (z[src] * z[dst]).sum(dim=-1)

    def forward(self, features, edge_index):
        z = self.encoder(features, edge_index)
        adj_rec = self.decoder(z)
        adj_filter = torch.nan_to_num(adj_rec, nan=0.0)
        return adj_filter
