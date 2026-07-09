"""
Compute LLM-guided edge reliability scores for each user-item interaction.

Uses causal attribute compatibility between users and items to score
how "genuine" each edge is. High scores indicate causally-compatible
interactions (user genuinely likes this type of business); low scores
indicate potentially noisy or random interactions.

Output: sparse CSR matrix [num_users, num_items] with values in [0, 1],
saved as .npz file.
"""

import json
import argparse
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def compute_causal_compatibility(user_causal_vec, item_causal_vec):
    """
    Compute compatibility between user preferences and item attributes
    in the canonical causal dimension space.

    Uses cosine similarity: high similarity = user's preferences align
    with what this item offers = more likely to be a genuine interaction.
    """
    u_norm = np.linalg.norm(user_causal_vec)
    i_norm = np.linalg.norm(item_causal_vec)

    if u_norm < 1e-8 or i_norm < 1e-8:
        return 0.5  # neutral when no information

    cos_sim = np.dot(user_causal_vec, item_causal_vec) / (u_norm * i_norm)
    # Map from [-1, 1] to [0, 1]
    score = (cos_sim + 1.0) / 2.0
    return float(np.clip(score, 0.0, 1.0))


def build_canonical_vectors_from_anchors(semantic_anchors, num_users, num_items):
    """
    If we already have frozen semantic anchors, we can use them directly
    rather than re-deriving canonical vectors. The anchor vectors encode
    the same causal information in a different space.
    """
    user_anchors = semantic_anchors[:num_users].numpy()
    item_anchors = semantic_anchors[num_users:].numpy()
    return user_anchors, item_anchors


def build_edge_score_matrix(user_anchors, item_anchors, edge_list,
                              num_users, num_items, batch_size=1024):
    """
    Build sparse edge score matrix from user-item causal compatibility.

    Args:
        user_anchors: [num_users, dim] user causal vectors
        item_anchors: [num_items, dim] item causal vectors
        edge_list: list of (user_idx, item_idx) tuples
        num_users, num_items: dimensions
        batch_size: batch size for cosine similarity computation

    Returns:
        scipy.sparse.csr_matrix [num_users, num_items]
    """
    # Build sparse matrix incrementally
    rows = []
    cols = []
    data = []

    # Group by user for efficient batching
    user_items = {}
    for u, i in edge_list:
        if u not in user_items:
            user_items[u] = []
        user_items[u].append(i)

    total_edges = len(edge_list)
    processed = 0

    with tqdm(total=total_edges, desc='Computing edge scores') as pbar:
        for user_idx, items in user_items.items():
            if user_idx >= num_users:
                continue

            user_vec = user_anchors[user_idx]  # [dim]

            # Batch compute cosine similarity
            for batch_start in range(0, len(items), batch_size):
                batch_items = items[batch_start:batch_start + batch_size]
                batch_item_indices = [i - num_users for i in batch_items
                                       if 0 <= i - num_users < num_items]
                if not batch_item_indices:
                    pbar.update(len(batch_items))
                    continue

                item_vecs = item_anchors[batch_item_indices]  # [B, dim]

                # Cosine similarity
                user_norm = np.linalg.norm(user_vec)
                item_norms = np.linalg.norm(item_vecs, axis=1)
                dots = np.dot(item_vecs, user_vec)

                for j, (item_idx, d, i_n) in enumerate(
                    zip(batch_items, dots, item_norms)
                ):
                    u_n = user_norm
                    if u_n < 1e-8 or i_n < 1e-8:
                        score = 0.5
                    else:
                        cos_sim = d / (u_n * i_n)
                        score = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))

                    rows.append(user_idx)
                    cols.append(int(item_idx) - num_users)
                    data.append(score)

                pbar.update(len(batch_items))
                processed += len(batch_items)

    matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(num_users, num_items),
        dtype=np.float32
    )

    # Compute statistics
    nonzero = matrix.nnz
    mean_score = np.mean(data) if data else 0.0
    print(f"Edge score matrix: {matrix.shape}, {nonzero} nonzeros, "
          f"mean={mean_score:.4f}, density={nonzero/(num_users*num_items):.6f}")

    return matrix


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute LLM edge reliability scores')
    parser.add_argument('--anchor_path', type=str,
                        default='./dataset/yelp_llm/llm_semantic_anchors.pt')
    parser.add_argument('--dataset_info_path', type=str,
                        default='./dataset/yelp_llm/dataset_info.json')
    parser.add_argument('--train_graph_path', type=str,
                        default='./dataset/yelp_llm/yelp_llm_train.bin')
    parser.add_argument('--output_path', type=str,
                        default='./dataset/yelp_llm/llm_edge_scores.npz')
    parser.add_argument('--batch_size', type=int, default=1024)
    args = parser.parse_args()

    # Load anchors
    print(f"Loading semantic anchors from {args.anchor_path}...")
    anchors = torch.load(args.anchor_path)
    print(f"Anchors: {anchors.shape}")

    # Load dataset info
    with open(args.dataset_info_path, 'r') as f:
        info = json.load(f)
    num_users = info['num_users']
    num_items = info['num_items']

    # Load training graph for edge list
    import dgl
    print(f"Loading train graph from {args.train_graph_path}...")
    train_g = dgl.load_graphs(args.train_graph_path)[0][0]
    train_src = train_g.edges()[0].tolist()
    train_dst = train_g.edges()[1].tolist()
    edge_list = [(int(u), int(i)) for u, i in zip(train_src, train_dst)]
    print(f"Training edges: {len(edge_list)}")

    # Build causal vectors from anchors
    user_anchors = anchors[:num_users].numpy()
    item_anchors = anchors[num_users:].numpy()

    # Compute edge scores
    matrix = build_edge_score_matrix(
        user_anchors, item_anchors, edge_list,
        num_users, num_items, batch_size=args.batch_size
    )

    # Save
    sp.save_npz(args.output_path, matrix)
    print(f"Saved edge score matrix {matrix.shape} to {args.output_path}")
