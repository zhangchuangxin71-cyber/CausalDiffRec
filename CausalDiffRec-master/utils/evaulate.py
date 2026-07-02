import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn.functional as F


def compute_loss_para(adj, device):
    pos_weight = ((adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum())
    norm = adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2)
    weight_mask = adj.view(-1) == 1
    weight_tensor = torch.ones(weight_mask.size(0))  # keep on CPU
    weight_tensor[weight_mask] = pos_weight
    return weight_tensor, norm


def get_acc(adj_rec, adj_label):
    labels_all = adj_label.view(-1).long()
    preds_all = (adj_rec > 0.5).view(-1).long()
    accuracy = (preds_all == labels_all).sum().float() / labels_all.size(0)
    return accuracy


def get_scores(edges_pos, edges_neg, adj_rec):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    adj_rec = adj_rec.cpu()
    # Predict on test set of edges
    preds = []
    for e in edges_pos:
        preds.append(sigmoid(adj_rec[e[0], e[1]].item()))

    preds_neg = []
    for e in edges_neg:
        preds_neg.append(sigmoid(adj_rec[e[0], e[1]].data))

    preds_all = np.hstack([preds, preds_neg])
    labels_all = np.hstack([np.ones(len(preds)), np.zeros(len(preds_neg))])
    roc_score = roc_auc_score(labels_all, preds_all)
    ap_score = average_precision_score(labels_all, preds_all)

    return roc_score, ap_score


def compute_vgae_loss(logits, adj, norm, vgae_model, weight_tensor):
    vgae_loss = norm * F.binary_cross_entropy(logits.view(-1), adj.view(-1), weight=weight_tensor)
    kl_divergence = 0.5 / logits.size(0) * (
            1 + 2 * vgae_model.log_std - vgae_model.mean ** 2 - torch.exp(vgae_model.log_std) ** 2).sum(
        1).mean()
    vgae_loss = vgae_loss - kl_divergence
    return vgae_loss


def compute_vgae_loss_sampled(z, edge_index, vgae_model, neg_ratio=1.0):
    """VGAE loss with sampled negative edges. Uses O(|E|) memory instead of O(N^2)."""
    pos_src, pos_dst = edge_index
    num_pos = pos_src.size(0)
    num_nodes = z.size(0)

    num_possible = num_nodes * num_nodes
    pos_weight = (num_possible - num_pos) / float(num_pos)
    norm = num_possible / float((num_possible - num_pos) * 2)

    num_neg = int(num_pos * neg_ratio)
    neg_src = torch.randint(0, num_nodes, (num_neg,), device=z.device)
    neg_dst = torch.randint(0, num_nodes, (num_neg,), device=z.device)

    pos_logits = (z[pos_src] * z[pos_dst]).sum(dim=-1)
    neg_logits = (z[neg_src] * z[neg_dst]).sum(dim=-1)

    all_logits = torch.cat([pos_logits, neg_logits])
    all_labels = torch.cat([torch.ones(num_pos, device=z.device),
                            torch.zeros(num_neg, device=z.device)])
    weights = torch.cat([torch.full((num_pos,), pos_weight, device=z.device),
                         torch.ones(num_neg, device=z.device)])

    vgae_loss = norm * F.binary_cross_entropy_with_logits(all_logits, all_labels, weight=weights)

    kl_divergence = 0.5 / num_nodes * (
            1 + 2 * vgae_model.log_std - vgae_model.mean ** 2 - torch.exp(vgae_model.log_std) ** 2).sum(1).mean()
    vgae_loss = vgae_loss - kl_divergence
    return vgae_loss


def adjust_loss(elbo, vgae_loss, infer_loss, reweight=True):
    if reweight:
        loss = 0.5 * (elbo + vgae_loss) + 0.1 * infer_loss
    else:
        loss = elbo + 0.5 * vgae_loss
    return loss

