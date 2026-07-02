# -*- coding: utf-8 -*-
"""
Build Douban dataset with paper-aligned preprocessing and OOD split.

Supports two modes:
  Mode A (--mode raw): Process raw Douban movie data with LLM text features.
      Requires raw interaction file + movie metadata with text descriptions.
  Mode B (--mode resplit): Re-split existing Douban DGL .bin files using
      the paper's popularity shift OOD rules. Keeps existing features.

Paper rules:
  1. Filter: rating >= 4, user >= 25 interactions, item >= 50 interactions
     (Mode A only; Mode B uses pre-filtered data)
  2. Popularity Shift OOD split:
     - 20% interactions as OOD test (uniform item popularity)
     - Remaining 80% split 7:1:2 -> train / val / IID test

Output:
  4 DGL graphs: train.bin, val.bin, iid_test.bin, ood_test.bin
  dataset_info.json

Usage (Mode A - from raw data):
  python data_process/process_douban_llm.py \
      --mode raw --data_dir /path/to/douban_raw \
      --output_dir ./dataset/douban_llm --target_dim 64

Usage (Mode B - resplit existing):
  python data_process/process_douban_llm.py \
      --mode resplit --input_dataset_dir ./dataset/douban \
      --output_dir ./dataset/douban_llm
"""

import os
import sys
import json
import argparse
import random
import numpy as np
import torch
import dgl
from collections import defaultdict, Counter

# LLM feature extractor (for Mode A)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from llm_feature_extract import load_qwen_model, encode_texts
    HAS_LLM = True
except ImportError:
    HAS_LLM = False


def parse_args():
    parser = argparse.ArgumentParser(description='Build Douban LLM dataset with OOD split')
    parser.add_argument('--mode', type=str, default='resplit', choices=['raw', 'resplit'],
                        help='"raw": from raw Douban data with LLM features; '
                             '"resplit": re-split existing DGL data with paper rules')
    # Mode A (raw) args
    parser.add_argument('--data_dir', type=str, default=None,
                        help='[Mode A] Directory with Douban raw data files')
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--target_dim', type=int, default=64,
                        help='Final feature dimension after PCA projection')
    # Mode B (resplit) args
    parser.add_argument('--input_dataset_dir', type=str, default='../dataset/douban',
                        help='[Mode B] Directory with existing douban_train_data.bin / douban_test_data.bin')
    # Common args
    parser.add_argument('--output_dir', type=str, default='../dataset/douban_llm',
                        help='Output directory for DGL .bin files')
    parser.add_argument('--min_user_inter', type=int, default=25,
                        help='Minimum user interactions (paper: 25)')
    parser.add_argument('--min_item_inter', type=int, default=50,
                        help='Minimum item interactions (paper: 50)')
    parser.add_argument('--min_rating', type=float, default=4.0,
                        help='Minimum rating for positive interaction (paper: 4)')
    parser.add_argument('--ood_ratio', type=float, default=0.2,
                        help='Fraction of interactions for OOD test set')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Train fraction of remaining (non-OOD) data')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='Validation fraction of remaining (non-OOD) data')
    parser.add_argument('--popularity_buckets', type=int, default=10,
                        help='Number of popularity buckets for uniform OOD sampling')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def popularity_shift_split(mapped_interactions, args):
    """
    Popularity Shift OOD split.

    1. Compute per-item popularity.
    2. Bucket items by popularity and sample uniformly from each bucket
       to get ood_ratio% of interactions.
    3. Split remaining interactions into train/val/iid_test.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)

    num_total = len(mapped_interactions)
    num_ood = int(num_total * args.ood_ratio)

    item_pop = defaultdict(int)
    item_interactions = defaultdict(list)
    for idx, (u, i) in enumerate(mapped_interactions):
        item_pop[i] += 1
        item_interactions[i].append(idx)

    items_sorted = sorted(item_interactions.keys(), key=lambda x: item_pop[x])
    n_items = len(items_sorted)
    bucket_size = max(1, n_items // args.popularity_buckets)

    ood_indices = set()
    samples_per_bucket = num_ood // args.popularity_buckets

    for b in range(args.popularity_buckets):
        start = b * bucket_size
        end = start + bucket_size if b < args.popularity_buckets - 1 else n_items
        bucket_items = items_sorted[start:end]

        bucket_indices = []
        for item in bucket_items:
            bucket_indices.extend(item_interactions[item])

        if bucket_indices:
            n_sample = min(samples_per_bucket, len(bucket_indices))
            sampled = random.sample(bucket_indices, n_sample)
            ood_indices.update(sampled)

    remaining_slots = num_ood - len(ood_indices)
    if remaining_slots > 0:
        remaining_indices = [i for i in range(num_total) if i not in ood_indices]
        if remaining_indices:
            extra = random.sample(remaining_indices, min(remaining_slots, len(remaining_indices)))
            ood_indices.update(extra)

    ood_indices = set(list(ood_indices)[:num_ood])

    remaining = [i for i in range(num_total) if i not in ood_indices]
    random.shuffle(remaining)

    n_remain = len(remaining)
    total_ratio = args.train_ratio + args.val_ratio + (1 - args.train_ratio - args.val_ratio)
    n_train = int(n_remain * args.train_ratio / total_ratio)
    n_val = int(n_remain * args.val_ratio / total_ratio)

    train_indices = set(remaining[:n_train])
    val_indices = set(remaining[n_train:n_train + n_val])
    iid_test_indices = set(remaining[n_train + n_val:])

    train_edges = [mapped_interactions[i] for i in sorted(train_indices)]
    val_edges = [mapped_interactions[i] for i in sorted(val_indices)]
    iid_test_edges = [mapped_interactions[i] for i in sorted(iid_test_indices)]
    ood_test_edges = [mapped_interactions[i] for i in sorted(ood_indices)]

    print(f"\nSplit summary:")
    for name, edges in [('Train', train_edges), ('Val', val_edges),
                         ('IID Test', iid_test_edges), ('OOD Test', ood_test_edges)]:
        print(f"  {name}: {len(edges)} ({100*len(edges)/num_total:.1f}%)")

    return train_edges, val_edges, iid_test_edges, ood_test_edges


def build_dgl_graph(edges, num_nodes, features):
    """Build a single DGL graph."""
    src = torch.tensor([e[0] for e in edges], dtype=torch.long)
    dst = torch.tensor([e[1] for e in edges], dtype=torch.long)
    g = dgl.graph((src, dst), num_nodes=num_nodes)
    g.ndata['feat'] = features.clone()
    return g


# ============================================================
# Mode A: From raw Douban data with LLM features
# ============================================================

def build_douban_item_text(info):
    """Build text description from Douban movie metadata."""
    parts = []
    if info.get('title'):
        parts.append(f"Movie: {info['title']}")
    if info.get('director'):
        parts.append(f"Director: {info['director']}")
    if info.get('actors'):
        actors = info['actors'] if isinstance(info['actors'], str) else ', '.join(info['actors'][:5])
        parts.append(f"Actors: {actors}")
    if info.get('genres'):
        genres = info['genres'] if isinstance(info['genres'], str) else ', '.join(info['genres'])
        parts.append(f"Genres: {genres}")
    if info.get('year'):
        parts.append(f"Year: {info['year']}")
    if info.get('rating'):
        parts.append(f"Rating: {info['rating']}")
    if info.get('summary'):
        parts.append(f"Summary: {info['summary'][:200]}")
    return ' | '.join(parts) if parts else 'Unknown movie'


def process_raw(args):
    """Mode A: Build from raw Douban data with LLM features."""
    if not HAS_LLM:
        raise ImportError("llm_feature_extract not available. Use --mode resplit instead.")

    # Load raw interactions (format: user_id, item_id, rating)
    interaction_file = os.path.join(args.data_dir, 'interactions.csv')
    if not os.path.exists(interaction_file):
        interaction_file = os.path.join(args.data_dir, 'ratings.csv')
    if not os.path.exists(interaction_file):
        raise FileNotFoundError(f"Interaction file not found in {args.data_dir}. "
                                "Expected interactions.csv or ratings.csv")

    import pandas as pd
    df = pd.read_csv(interaction_file)
    print(f"Loaded {len(df)} raw interactions")

    # Map to standard column names
    col_map = {}
    for col in df.columns:
        if col.lower() in ('user_id', 'userid', 'user'):
            col_map[col] = 'user_id'
        elif col.lower() in ('item_id', 'itemid', 'movie_id', 'movieid', 'item'):
            col_map[col] = 'item_id'
        elif col.lower() in ('rating', 'score', 'stars'):
            col_map[col] = 'rating'
    df = df.rename(columns=col_map)

    # Filter by rating
    df = df[df['rating'] >= args.min_rating]
    print(f"After rating filter (>= {args.min_rating}): {len(df)}")

    # Count and filter
    user_counts = Counter(df['user_id'])
    item_counts = Counter(df['item_id'])
    valid_users = {u for u, c in user_counts.items() if c >= args.min_user_inter}
    valid_items = {i for i, c in item_counts.items() if c >= args.min_item_inter}
    print(f"Valid: {len(valid_users)} users, {len(valid_items)} items")

    df = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
    user_list = sorted(valid_users)
    item_list = sorted(valid_items)
    user2id = {u: i for i, u in enumerate(user_list)}
    item2id = {m: i + len(user_list) for i, m in enumerate(item_list)}

    num_users = len(user_list)
    num_items = len(item_list)
    total_nodes = num_users + num_items

    interactions = [(user2id[row['user_id']], item2id[row['item_id']])
                    for _, row in df.iterrows()]
    print(f"Total mapped interactions: {len(interactions)}")

    # OOD split
    train_edges, val_edges, iid_test_edges, ood_test_edges = popularity_shift_split(interactions, args)

    # Load movie metadata and extract LLM features
    meta_file = os.path.join(args.data_dir, 'movie_metadata.csv')
    if not os.path.exists(meta_file):
        meta_file = os.path.join(args.data_dir, 'movies.csv')
    if os.path.exists(meta_file):
        meta_df = pd.read_csv(meta_file)
        # Map original ID to metadata
        id_col = None
        for col in meta_df.columns:
            if col.lower() in ('item_id', 'itemid', 'movie_id', 'movieid'):
                id_col = col
                break
        if id_col is None:
            id_col = meta_df.columns[0]

        id_to_meta = {}
        for _, row in meta_df.iterrows():
            id_to_meta[str(row[id_col])] = row.to_dict()

        # Reverse mapping from internal ID to original ID
        id2orig_item = {v: k for k, v in item2id.items()}

        tokenizer, model = load_qwen_model(args.model_path, args.device)
        item_texts = []
        for idx in range(num_items):
            orig_id = str(id2orig_item.get(idx + num_users, ''))
            info = id_to_meta.get(orig_id, {})
            item_texts.append(build_douban_item_text(info))

        raw_embeddings = encode_texts(item_texts, tokenizer, model, args.device,
                                       batch_size=args.batch_size, max_length=256)

        if args.target_dim < raw_embeddings.shape[-1]:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=args.target_dim, random_state=args.seed)
            projected = pca.fit_transform(raw_embeddings.numpy())
            item_embs = torch.tensor(projected, dtype=torch.float32)
            item_embs = torch.nn.functional.normalize(item_embs, p=2, dim=-1)
        else:
            item_embs = raw_embeddings.float()
    else:
        # No metadata: use random features as fallback
        print("WARNING: No movie metadata found. Using random features.")
        item_embs = torch.randn(num_items, args.target_dim)
        item_embs = torch.nn.functional.normalize(item_embs, p=2, dim=-1)

    # User features = mean of item features
    user_items_map = defaultdict(set)
    for u, i in interactions:
        user_items_map[u].add(i)
    user_embs = torch.zeros(num_users, item_embs.shape[-1])
    for u, items in user_items_map.items():
        valid = [i - num_users for i in items if 0 <= i - num_users < num_items]
        if valid:
            user_embs[u] = item_embs[valid].mean(dim=0)
    user_embs = torch.nn.functional.normalize(user_embs, p=2, dim=-1)

    combined_features = torch.cat([user_embs, item_embs], dim=0)
    return train_edges, val_edges, iid_test_edges, ood_test_edges, combined_features, num_users, num_items


# ============================================================
# Mode B: Re-split existing DGL data
# ============================================================

def process_resplit(args):
    """Mode B: Re-split existing Douban DGL data with paper OOD rules."""
    train_path = os.path.join(args.input_dataset_dir, 'douban_train_data.bin')
    test_path = os.path.join(args.input_dataset_dir, 'douban_test_data.bin')

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(f"Douban DGL files not found in {args.input_dataset_dir}")

    print(f"Loading existing Douban graphs...")
    train_g = dgl.load_graphs(train_path)[0][0]
    test_g = dgl.load_graphs(test_path)[0][0]

    # Extract all edges (user->item directed)
    train_src, train_dst = train_g.edges()
    test_src, test_dst = test_g.edges()

    train_edges_list = [(int(train_src[i]), int(train_dst[i])) for i in range(len(train_src))]
    test_edges_list = [(int(test_src[i]), int(test_dst[i])) for i in range(len(test_src))]

    all_edges = train_edges_list + test_edges_list
    print(f"Loaded {len(train_edges_list)} train + {len(test_edges_list)} test = {len(all_edges)} total edges")

    # Determine user/item counts from node IDs
    all_src = [e[0] for e in all_edges]
    all_dst = [e[1] for e in all_edges]
    max_user = max(all_src)
    num_users = max_user + 1
    num_items = max(all_dst) - max_user
    total_nodes = num_users + num_items

    print(f"Deduced: {num_users} users, {num_items} items, {total_nodes} total nodes")

    # Re-split all edges with paper rules
    train_edges, val_edges, iid_test_edges, ood_test_edges = popularity_shift_split(all_edges, args)

    # Use existing features (from train graph, which has all nodes)
    combined_features = train_g.ndata['feat']
    print(f"Keeping existing features: {combined_features.shape}")

    return train_edges, val_edges, iid_test_edges, ood_test_edges, combined_features, num_users, num_items


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'raw':
        print("Mode A: Building from raw Douban data with LLM features")
        result = process_raw(args)
    else:
        print("Mode B: Re-splitting existing Douban DGL data with paper OOD rules")
        result = process_resplit(args)

    train_edges, val_edges, iid_test_edges, ood_test_edges, features, num_users, num_items = result
    total_nodes = num_users + num_items

    print(f"\nFinal dataset: {num_users} users, {num_items} items, "
          f"{total_nodes} nodes, {len(train_edges)+len(val_edges)+len(iid_test_edges)+len(ood_test_edges)} edges")
    density = (len(train_edges) + len(val_edges) + len(iid_test_edges) + len(ood_test_edges)) / (num_users * num_items)
    print(f"Density: {density:.2e}")

    # Build and save 4 DGL graphs
    edge_lists = {
        'train': train_edges, 'val': val_edges,
        'iid_test': iid_test_edges, 'ood_test': ood_test_edges,
    }

    for name, edges in edge_lists.items():
        g = build_dgl_graph(edges, total_nodes, features)
        path = os.path.join(args.output_dir, f'douban_llm_{name}.bin')
        dgl.save_graphs(path, g)
        print(f"Saved {name}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

    # Save metadata
    info = {
        'num_users': num_users, 'num_items': num_items,
        'total_nodes': total_nodes,
        'total_interactions': sum(len(e) for e in edge_lists.values()),
        'edges': {name: len(e) for name, e in edge_lists.items()},
        'feature_dim': features.shape[-1],
        'density': density,
        'split': {
            'ood_ratio': args.ood_ratio,
            'train_ratio': args.train_ratio, 'val_ratio': args.val_ratio,
            'popularity_buckets': args.popularity_buckets,
        },
        'filter': {
            'min_rating': args.min_rating,
            'min_user_inter': args.min_user_inter,
            'min_item_inter': args.min_item_inter,
        },
        'mode': args.mode,
    }
    info_path = os.path.join(args.output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"Metadata saved to {info_path}")
    print("\nDone! Douban LLM dataset created.")


if __name__ == '__main__':
    main()
