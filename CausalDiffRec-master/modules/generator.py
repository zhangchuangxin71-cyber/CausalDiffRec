"""
Sparse environment generator with low-rank policy (B_k = U_k @ V_k^T).
Avoids dense (n,n) matrices by processing columns in chunks on GPU.
Memory: O(K * n * r) instead of O(K * n^2).
"""
import torch
import torch.nn as nn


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

    def forward(self, n, num_sample, k, edge_index, noise_level=0.8):
        dev = self.gpu_device

        if edge_index.device != dev:
            edge_index = edge_index.to(dev)

        num_edges = edge_index.shape[1]

        # --- 1. Sparse noise: drop edges + add random edges ---
        drop_mask = torch.rand(num_edges, device=dev) > noise_level
        kept_edges = edge_index[:, drop_mask]

        num_random = int(num_edges * noise_level * 10)
        rand_src = torch.randint(0, n, (num_random,), device=dev)
        rand_dst = torch.randint(0, n, (num_random,), device=dev)
        rand_edges = torch.stack([rand_src, rand_dst], dim=0)

        current = torch.cat([kept_edges, rand_edges], dim=1)  # (2, E')

        # --- 2. Low-rank policy: sample M edges per column ---
        Uk = self.U[k].to(dtype=torch.float32, device=dev)  # (n, r)
        Vk = self.V[k].to(dtype=torch.float32, device=dev)  # (n, r)

        chunk_size = 512
        all_S = []
        log_p_parts = []
        entropy_parts = []
        num_entropy_cols = min(1024, n)

        for c_start in range(0, n, chunk_size):
            c_end = min(c_start + chunk_size, n)
            V_chunk = Vk[c_start:c_end]  # (chunk, r)

            # scores[i,j] = dot(Uk[i], Vk[j]) for all i, all j in chunk
            scores = torch.matmul(Uk, V_chunk.t())  # (n, chunk)

            # Sample from softmax(scores, dim=0) for each column
            P_chunk = torch.softmax(scores.t(), dim=-1)  # (chunk, n)
            S_chunk = torch.multinomial(P_chunk, num_samples=num_sample, replacement=False)  # (chunk, s)
            all_S.append(S_chunk)

            # Compute log_p: log probability of sampled edges
            logsumexp_scores = torch.logsumexp(scores, dim=0)  # (chunk,)

            # For each sample, get the score of the sampled row
            chunk_log_p_sum = torch.zeros(c_end - c_start, device=dev)
            for s_idx in range(num_sample):
                sampled_rows = S_chunk[:, s_idx]  # (chunk,)
                # dot(Uk[sampled_rows], V_chunk) element-wise then sum over rank
                sampled_scores = (Uk[sampled_rows] * V_chunk).sum(dim=-1)  # (chunk,)
                chunk_log_p_sum = chunk_log_p_sum + sampled_scores

            log_p_chunk = chunk_log_p_sum - logsumexp_scores  # (chunk,)
            log_p_parts.append(log_p_chunk)

            # Entropy estimate on a subset of columns (memory-efficient)
            if c_start < num_entropy_cols:
                entropy_end = min(c_end, num_entropy_cols)
                ent_chunk_len = entropy_end - c_start
                ent_scores = scores[:, :ent_chunk_len]  # (n, ent_chunk_len)
                ent_log_P = torch.log_softmax(ent_scores, dim=0)  # (n, ent_chunk_len)
                ent_P = torch.exp(ent_log_P)  # (n, ent_chunk_len)
                ent = -torch.sum(ent_P * ent_log_P, dim=0)  # (ent_chunk_len,)
                entropy_parts.append(ent)

            # Free intermediate tensors
            del scores, P_chunk

        # Combine results
        S = torch.cat(all_S, dim=0)  # (n, num_sample)
        log_p = torch.cat(log_p_parts, dim=0)  # (n,)
        entropy = torch.cat(entropy_parts, dim=0).mean() if entropy_parts else torch.tensor(0.0, device=dev)

        del Uk, Vk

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

        return out_edges, log_p, entropy
