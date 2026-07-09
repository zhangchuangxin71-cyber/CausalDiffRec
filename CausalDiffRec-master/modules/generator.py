"""
Sparse environment generator with low-rank policy (B_k = U_k @ V_k^T).
Avoids dense (n,n) matrices by processing columns in chunks on GPU.
Memory: O(K * n * r) instead of O(K * n^2).
Uses gradient checkpointing to avoid O(n * n_chunks) autograd memory.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class Graph_Editer(nn.Module):
    def __init__(self, K, n, device, rank=64):
        super(Graph_Editer, self).__init__()
        self.K = K
        self.n = n
        self.rank = rank
        self.gpu_device = device
        self.U = nn.Parameter(torch.randn(K, n, rank) * 0.01)
        self.V = nn.Parameter(torch.randn(K, n, rank) * 0.01)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.U)
        nn.init.uniform_(self.V)

    @staticmethod
    def _chunk_forward(Uk, V_chunk, num_sample):
        """Compute S_chunk and log_p_chunk for one column chunk.
        Wrapped in checkpoint() to free intermediates after forward."""
        scores = torch.matmul(Uk, V_chunk.t())  # (n, chunk)
        logsumexp_scores = torch.logsumexp(scores, dim=0)  # (chunk,)

        scores_t = scores.t()  # (chunk, n)
        P_chunk = torch.softmax(scores_t, dim=-1)  # (chunk, n)
        S_chunk = torch.multinomial(P_chunk, num_samples=num_sample, replacement=False)  # (chunk, s)

        chunk_log_p_sum = torch.zeros(V_chunk.shape[0], device=V_chunk.device, dtype=scores.dtype)
        for s_idx in range(num_sample):
            sampled_rows = S_chunk[:, s_idx]  # (chunk,)
            sampled_scores = (Uk[sampled_rows] * V_chunk).sum(dim=-1)  # (chunk,)
            chunk_log_p_sum = chunk_log_p_sum + sampled_scores

        log_p_chunk = chunk_log_p_sum - logsumexp_scores  # (chunk,)
        return S_chunk, log_p_chunk

    def forward(self, n, num_sample, k, edge_index, noise_level=0.8,
                edge_score_provider=None, num_users=None, prior_strength=0.3):
        dev = self.gpu_device

        if edge_index.device != dev:
            edge_index = edge_index.to(dev)

        num_edges = edge_index.shape[1]

        # --- 1. Sparse noise: drop edges + add random edges ---
        # LLM-guided dropout: if edge scores available, retain high-score edges
        if edge_score_provider is not None and num_users is not None:
            src, dst = edge_index
            llm_scores = edge_score_provider.get_edge_scores(src, dst, num_users)
            # High score -> low drop probability
            drop_prob = noise_level * (1.0 - prior_strength * llm_scores)
            drop_prob = torch.clamp(drop_prob, 0.0, 1.0)
            keep_prob = (1.0 - drop_prob).to(dev)
            keep_mask = torch.rand(num_edges, device=dev) < keep_prob
            kept_edges = edge_index[:, keep_mask]
            edge_prior_loss = -torch.mean((2.0 * llm_scores.to(dev) - 1.0) * keep_mask.float())
        else:
            drop_mask = torch.rand(num_edges, device=dev) > noise_level
            kept_edges = edge_index[:, drop_mask]
            edge_prior_loss = torch.tensor(0.0, device=dev)

        num_random = int(num_edges * noise_level * 10)

        # LLM-guided edge addition: prefer high-compatibility (user, item) pairs
        if edge_score_provider is not None and num_users is not None:
            rand_src = torch.randint(0, num_users, (num_random * 3,), device=dev)
            rand_dst = torch.randint(num_users, n, (num_random * 3,), device=dev)
            cand_scores = edge_score_provider.get_edge_scores(rand_src, rand_dst, num_users)
            cand_scores = torch.clamp(cand_scores, min=1e-8).to(dev)
            # Temperature-scaled softmax for weighted sampling
            sample_probs = torch.softmax(cand_scores / 0.5, dim=0)
            selected = torch.multinomial(sample_probs, num_random, replacement=False)
            rand_edges = torch.stack([rand_src[selected], rand_dst[selected]], dim=0)
        else:
            rand_src = torch.randint(0, n, (num_random,), device=dev)
            rand_dst = torch.randint(0, n, (num_random,), device=dev)
            rand_edges = torch.stack([rand_src, rand_dst], dim=0)

        current = torch.cat([kept_edges, rand_edges], dim=1)  # (2, E')

        # --- 2. Low-rank policy: sample M edges per column ---
        Uk = self.U[k].to(dtype=torch.float32, device=dev)  # (n, r)
        Vk = self.V[k].to(dtype=torch.float32, device=dev)  # (n, r)

        chunk_size = 2048
        all_S = []
        log_p_parts = []
        entropy_parts = []
        num_entropy_cols = min(512, n)

        for c_start in range(0, n, chunk_size):
            c_end = min(c_start + chunk_size, n)
            V_chunk = Vk[c_start:c_end]  # (chunk, r)

            # Use checkpoint to free intermediates after each chunk.
            # During backward, the chunk is recomputed (2x compute, but O(chunk) memory).
            S_chunk, log_p_chunk = checkpoint(
                self._chunk_forward, Uk, V_chunk, num_sample,
                use_reentrant=False,
            )
            all_S.append(S_chunk.cpu())
            log_p_parts.append(log_p_chunk.cpu())

            # Entropy estimate on a subset of columns.
            # Only 512 columns (8 chunks) — autograd memory is negligible.
            if c_start < num_entropy_cols:
                entropy_end = min(c_end, num_entropy_cols)
                ent_chunk_len = entropy_end - c_start
                ent_scores = torch.matmul(Uk, Vk[c_start:entropy_end].t())  # (n, ent_chunk_len)
                ent_log_P = torch.log_softmax(ent_scores, dim=0)
                ent = -torch.sum(ent_log_P.exp() * ent_log_P, dim=0)  # (ent_chunk_len,)
                entropy_parts.append(ent.cpu())
                del ent, ent_log_P, ent_scores

        # Combine results on CPU, move S back to GPU for toggle
        S = torch.cat(all_S, dim=0).to(dev)  # (n, num_sample)
        log_p = torch.cat(log_p_parts, dim=0).to(dev)  # (n,)
        entropy = torch.cat(entropy_parts, dim=0).mean() if entropy_parts else torch.tensor(0.0, device=dev)

        del Uk, Vk
        del all_S, log_p_parts, entropy_parts

        # --- 3. Toggle M edges (add if absent, remove if present) ---
        col_idx = torch.arange(0, n, device=dev).unsqueeze(1).repeat(1, num_sample)  # (n, s)

        m_src = S.reshape(-1).long()
        m_dst = col_idx.reshape(-1).long()

        cur_hash = current[0].long() * n + current[1].long()
        m_hash = m_src * n + m_dst

        overlap_mask = torch.isin(m_hash, cur_hash)
        m_hash_overlap = m_hash[overlap_mask]

        m_hash_new = m_hash[~overlap_mask]

        keep_mask = ~torch.isin(cur_hash, m_hash_overlap)
        current = current[:, keep_mask]

        m_src_new = m_src[~overlap_mask]
        m_dst_new = m_dst[~overlap_mask]
        m_new = torch.stack([m_src_new, m_dst_new], dim=0)

        if m_new.shape[1] > 0:
            out_edges = torch.cat([current, m_new], dim=1)
        else:
            out_edges = current

        return out_edges, log_p, entropy, edge_prior_loss
