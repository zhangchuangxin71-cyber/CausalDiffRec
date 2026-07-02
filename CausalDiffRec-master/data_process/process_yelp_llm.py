# -*- coding: utf-8 -*-
"""
Process raw Yelp Open Dataset into DGL graphs with LLM text features,
following the CausalDiffRec paper's preprocessing rules (Appendix C).

Paper rules:
  1. Filter: stars >= 4, user >= 25 interactions, item >= 50 interactions
  2. Popularity Shift OOD split:
     - 20% interactions as OOD test (uniform item popularity distribution)
     - Remaining 80% split 7:1:2 -> train / val / IID test
  3. LLM text encoding via Qwen2-1.5B-Instruct -> PCA to target_dim
  4. User features = mean of interacted item features

Output:
  4 DGL graphs: train.bin, val.bin, iid_test.bin, ood_test.bin
  dataset_info.json with metadata

Usage:
  python data_process/process_yelp_llm.py \
      --data_dir /path/to/yelp_json \
      --output_dir ./dataset/yelp_llm \
      --target_dim 64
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_feature_extract import load_qwen_model, encode_texts, build_item_text


def parse_args():
    parser = argparse.ArgumentParser(description='Build Yelp LLM dataset with OOD split')
    parser.add_argument('--mode', type=str, default='raw', choices=['raw', 'resplit'],
                        help='"raw": from Yelp JSON with LLM features; '
                             '"resplit": re-split existing yelp_llm DGL data with paper rules')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='[Mode raw] Directory containing Yelp JSON files (business.json, review.json)')
    parser.add_argument('--input_dataset_dir', type=str, default='../dataset/yelp_llm',
                        help='[Mode resplit] Directory with existing yelp_train_data.bin / yelp_test_data.bin')
    parser.add_argument('--output_dir', type=str, default='../dataset/yelp_llm',
                        help='Output directory for DGL .bin files')
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--target_dim', type=int, default=64,
                        help='Final feature dimension after PCA projection')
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


def load_reviews(data_dir, min_rating):
    """Pass 1: stream reviews, count user/item frequencies."""
    review_path = os.path.join(data_dir, 'review.json')
    if not os.path.exists(review_path):
        alt = os.path.join(data_dir, 'yelp_academic_dataset_review.json')
        if os.path.exists(alt):
            review_path = alt
        else:
            raise FileNotFoundError(f"review.json not found in {data_dir}")

    print(f"Pass 1: Counting interactions (stars >= {min_rating}) from {review_path}...")
    user_counts = Counter()
    item_counts = Counter()
    total_lines = 0
    sample_reviews = []  # keep raw reviews for second pass

    with open(review_path, 'r') as f:
        for line in f:
            try:
                r = json.loads(line.strip())
                if r.get('stars', 0) >= min_rating:
                    u_id = r['user_id']
                    b_id = r['business_id']
                    user_counts[u_id] += 1
                    item_counts[b_id] += 1
                    sample_reviews.append((u_id, b_id))
                total_lines += 1
                if total_lines % 1000000 == 0:
                    print(f"  Processed {total_lines:,} lines...")
            except json.JSONDecodeError:
                continue

    print(f"Pass 1 done: {total_lines:,} reviews, {len(user_counts)} users, "
          f"{len(item_counts)} items with positive ratings")
    return user_counts, item_counts, sample_reviews


def filter_and_map(user_counts, item_counts, sample_reviews, min_user_inter, min_item_inter):
    """Filter users/items by interaction threshold and map to 0-indexed IDs."""
    valid_users = {u for u, c in user_counts.items() if c >= min_user_inter}
    valid_items = {b for b, c in item_counts.items() if c >= min_item_inter}

    print(f"After filtering (user>={min_user_inter}, item>={min_item_inter}): "
          f"{len(valid_users)} users, {len(valid_items)} items")

    filtered = [(u, b) for u, b in sample_reviews if u in valid_users and b in valid_items]
    print(f"Filtered interactions: {len(filtered)}")

    user_list = sorted(valid_users)
    item_list = sorted(valid_items)
    user2id = {u: i for i, u in enumerate(user_list)}
    item2id = {b: i + len(user_list) for i, b in enumerate(item_list)}

    mapped = [(user2id[u], item2id[b]) for u, b in filtered]
    return mapped, user2id, item2id, user_list, item_list


def popularity_shift_split(mapped_interactions, num_users, num_items, args):
    """
    Popularity Shift OOD split (paper Section 3.2 / Appendix C).

    1. Compute per-item popularity (interaction count).
    2. Bucket items into equal-frequency popularity buckets.
    3. From each bucket, uniformly sample interactions to form the OOD test set
       (total = ood_ratio of all interactions). This ensures uniform item popularity
       distribution in the OOD set.
    4. Split the remaining interactions 7:1:2 into train / val / IID test.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)

    num_total = len(mapped_interactions)
    num_ood = int(num_total * args.ood_ratio)

    # Compute item popularity
    item_pop = defaultdict(int)
    for u, i in mapped_interactions:
        item_pop[i] += 1

    # Group interactions by item popularity for bucketing
    item_interactions = defaultdict(list)
    for idx, (u, i) in enumerate(mapped_interactions):
        item_interactions[i].append(idx)

    items_sorted = sorted(item_interactions.keys(), key=lambda x: item_pop[x])
    n_items = len(items_sorted)
    bucket_size = max(1, n_items // args.popularity_buckets)

    # Sample uniformly from each popularity bucket
    ood_indices = set()
    samples_per_bucket = num_ood // args.popularity_buckets

    for b in range(args.popularity_buckets):
        start = b * bucket_size
        end = start + bucket_size if b < args.popularity_buckets - 1 else n_items
        bucket_items = items_sorted[start:end]

        bucket_interaction_indices = []
        for item in bucket_items:
            bucket_interaction_indices.extend(item_interactions[item])

        if bucket_interaction_indices:
            n_sample = min(samples_per_bucket, len(bucket_interaction_indices))
            sampled = random.sample(bucket_interaction_indices, n_sample)
            ood_indices.update(sampled)

    # Fill remaining OOD slots if any bucket was under-sampled
    remaining_slots = num_ood - len(ood_indices)
    if remaining_slots > 0:
        remaining_indices = [i for i in range(num_total) if i not in ood_indices]
        if remaining_indices:
            extra = random.sample(remaining_indices, min(remaining_slots, len(remaining_indices)))
            ood_indices.update(extra)

    ood_indices = set(list(ood_indices)[:num_ood])  # Clip to exact target

    # Split remaining (non-OOD) interactions: 70% train, 10% val, 20% IID test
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
    print(f"  Train:     {len(train_edges)} ({100*len(train_edges)/num_total:.1f}%)")
    print(f"  Val:       {len(val_edges)} ({100*len(val_edges)/num_total:.1f}%)")
    print(f"  IID Test:  {len(iid_test_edges)} ({100*len(iid_test_edges)/num_total:.1f}%)")
    print(f"  OOD Test:  {len(ood_test_edges)} ({100*len(ood_test_edges)/num_total:.1f}%)")

    # Report OOD popularity distribution
    ood_items = [i for _, i in ood_test_edges]
    ood_pop = Counter(ood_items)
    iid_items = [i for _, i in train_edges + val_edges + iid_test_edges]
    iid_pop = Counter(iid_items)
    print(f"  OOD item pop (mean): {np.mean(list(ood_pop.values())):.1f}, "
          f"IID item pop (mean): {np.mean(list(iid_pop.values())):.1f}")

    return train_edges, val_edges, iid_test_edges, ood_test_edges


def load_business_metadata(data_dir):
    """Load business.json metadata for text feature construction."""
    business_path = os.path.join(data_dir, 'business.json')
    if not os.path.exists(business_path):
        alt = os.path.join(data_dir, 'yelp_academic_dataset_business.json')
        if os.path.exists(alt):
            business_path = alt
        else:
            raise FileNotFoundError(f"business.json not found in {data_dir}")

    print(f"Loading business metadata from {business_path}...")
    business_info = {}
    with open(business_path, 'r') as f:
        for line in f:
            try:
                b = json.loads(line.strip())
                business_info[b['business_id']] = b
            except json.JSONDecodeError:
                continue
    print(f"Loaded metadata for {len(business_info)} businesses")
    return business_info


def generate_item_embeddings(item_list, business_info, tokenizer, model, args):
    """Generate LLM embeddings for all items, then PCA-project."""
    item_texts = []
    for biz_id in item_list:
        info = business_info.get(biz_id, {})
        text = build_item_text(info)
        item_texts.append(text)

    print(f"Encoding {len(item_texts)} items with Qwen2-1.5B...")
    raw_embeddings = encode_texts(item_texts, tokenizer, model, args.device,
                                   batch_size=args.batch_size, max_length=256)
    print(f"Raw embeddings shape: {raw_embeddings.shape}")

    if args.target_dim < raw_embeddings.shape[-1]:
        from sklearn.decomposition import PCA
        print(f"PCA: {raw_embeddings.shape[-1]} -> {args.target_dim}")
        pca = PCA(n_components=args.target_dim, random_state=args.seed)
        emb_np = raw_embeddings.numpy()
        projected = pca.fit_transform(emb_np)
        item_embs = torch.tensor(projected, dtype=torch.float32)
        item_embs = torch.nn.functional.normalize(item_embs, p=2, dim=-1)
        exp_var = pca.explained_variance_ratio_.sum()
        print(f"PCA explained variance: {exp_var:.3f}")
    else:
        item_embs = raw_embeddings.float()

    return item_embs


def generate_user_embeddings(user_list, user_items_map, item_embs, num_users):
    """User embeddings = mean of interacted item embeddings, L2-normalized."""
    feat_dim = item_embs.shape[-1]
    user_embs = torch.zeros(len(user_list), feat_dim)

    for user_idx in range(len(user_list)):
        items = user_items_map.get(user_idx, set())
        if items:
            item_indices = [i - num_users for i in items]
            valid = [idx for idx in item_indices if 0 <= idx < item_embs.shape[0]]
            if valid:
                user_embs[user_idx] = item_embs[valid].mean(dim=0)

    user_embs = torch.nn.functional.normalize(user_embs, p=2, dim=-1)
    return user_embs


def build_dgl_graph(edges, num_nodes, features):
    """Build a single DGL graph with given edges and features."""
    src = torch.tensor([e[0] for e in edges], dtype=torch.long)
    dst = torch.tensor([e[1] for e in edges], dtype=torch.long)
    g = dgl.graph((src, dst), num_nodes=num_nodes)
    g.ndata['feat'] = features.clone()
    return g


def process_resplit(args):
    """Mode resplit: Re-split existing yelp_llm DGL data with paper OOD rules."""
    train_path = os.path.join(args.input_dataset_dir, 'yelp_train_data.bin')
    test_path = os.path.join(args.input_dataset_dir, 'yelp_test_data.bin')

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(f"Existing yelp_llm DGL files not found in {args.input_dataset_dir}. "
                                "Use --mode raw with --data_dir for building from Yelp JSON.")

    print(f"Loading existing yelp_llm graphs from {args.input_dataset_dir}...")
    train_g = dgl.load_graphs(train_path)[0][0]
    test_g = dgl.load_graphs(test_path)[0][0]

    train_edges_raw = [(int(train_g.edges()[0][i]), int(train_g.edges()[1][i]))
                       for i in range(train_g.number_of_edges())]
    test_edges_raw = [(int(test_g.edges()[0][i]), int(test_g.edges()[1][i]))
                      for i in range(test_g.number_of_edges())]

    all_edges = train_edges_raw + test_edges_raw
    print(f"Loaded {len(train_edges_raw)} train + {len(test_edges_raw)} test = {len(all_edges)} total edges")

    all_src = [e[0] for e in all_edges]
    all_dst = [e[1] for e in all_edges]
    max_user = max(all_src)
    num_users = max_user + 1
    num_items = max(all_dst) - max_user
    total_nodes = num_users + num_items

    print(f"Deduced: {num_users} users, {num_items} items, {total_nodes} total nodes")

    # Re-split with paper rules
    train_edges, val_edges, iid_test_edges, ood_test_edges = popularity_shift_split(all_edges, num_users, num_items, args)

    # Keep existing features
    combined_features = train_g.ndata['feat']
    print(f"Keeping existing features: {combined_features.shape}")

    return train_edges, val_edges, iid_test_edges, ood_test_edges, combined_features, num_users, num_items


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.mode == 'resplit':
        print("Mode: Re-splitting existing yelp_llm DGL data with paper OOD rules")
        os.makedirs(args.output_dir, exist_ok=True)
        train_edges, val_edges, iid_test_edges, ood_test_edges, combined_features, num_users, num_items = \
            process_resplit(args)
        total_nodes = num_users + num_items

        # Save graph files
        edge_lists = {
            'train': train_edges, 'val': val_edges,
            'iid_test': iid_test_edges, 'ood_test': ood_test_edges,
        }
        for name, edges in edge_lists.items():
            g = build_dgl_graph(edges, total_nodes, combined_features)
            path = os.path.join(args.output_dir, f'yelp_llm_{name}.bin')
            dgl.save_graphs(path, g)
            print(f"Saved {name}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

        # Save metadata
        info = {
            'num_users': num_users, 'num_items': num_items,
            'total_nodes': total_nodes,
            'total_interactions': sum(len(e) for e in edge_lists.values()),
            'edges': {name: len(e) for name, e in edge_lists.items()},
            'feature_dim': combined_features.shape[-1],
            'split': {
                'ood_ratio': args.ood_ratio,
                'train_ratio': args.train_ratio, 'val_ratio': args.val_ratio,
                'popularity_buckets': args.popularity_buckets,
            },
            'mode': 'resplit',
        }
        info_path = os.path.join(args.output_dir, 'dataset_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"Metadata saved to {info_path}")
        print("\nDone! Re-split complete.")
        return

    # ---- Mode raw: build from Yelp JSON ----
    if not args.data_dir:
        raise ValueError("--data_dir is required for --mode raw")
    os.makedirs(args.output_dir, exist_ok=True)

    user_counts, item_counts, sample_reviews = load_reviews(args.data_dir, args.min_rating)
    mapped, user2id, item2id, user_list, item_list = filter_and_map(
        user_counts, item_counts, sample_reviews, args.min_user_inter, args.min_item_inter)

    num_users = len(user_list)
    num_items = len(item_list)
    total_nodes = num_users + num_items

    print(f"\nDataset: {num_users} users, {num_items} items, "
          f"{total_nodes} nodes, {len(mapped)} interactions")
    density = len(mapped) / (num_users * num_items)
    print(f"Density: {density:.2e}")

    # ---- Step 3: Popularity Shift OOD split ----
    train_edges, val_edges, iid_test_edges, ood_test_edges = popularity_shift_split(
        mapped, num_users, num_items, args)

    # ---- Step 4: LLM item features ----
    business_info = load_business_metadata(args.data_dir)
    tokenizer, model = load_qwen_model(args.model_path, args.device)
    item_embs = generate_item_embeddings(item_list, business_info, tokenizer, model, args)

    # ---- Step 5: User features from item aggregation ----
    user_items = defaultdict(set)
    for u, i in mapped:
        user_items[u].add(i)
    user_embs = generate_user_embeddings(user_list, user_items, item_embs, num_users)

    combined_features = torch.cat([user_embs, item_embs], dim=0)
    print(f"Combined features: {combined_features.shape}")

    # ---- Step 6: Build and save 4 DGL graphs ----
    graphs = {
        'train': build_dgl_graph(train_edges, total_nodes, combined_features),
        'val': build_dgl_graph(val_edges, total_nodes, combined_features),
        'iid_test': build_dgl_graph(iid_test_edges, total_nodes, combined_features),
        'ood_test': build_dgl_graph(ood_test_edges, total_nodes, combined_features),
    }

    for name, g in graphs.items():
        path = os.path.join(args.output_dir, f'yelp_llm_{name}.bin')
        dgl.save_graphs(path, g)
        print(f"Saved {name}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges -> {path}")

    # ---- Step 7: Save metadata ----
    info = {
        'num_users': num_users, 'num_items': num_items,
        'total_nodes': total_nodes, 'total_interactions': len(mapped),
        'edges': {name: g.number_of_edges() for name, g in graphs.items()},
        'feature_dim': combined_features.shape[-1],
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
        }
    }
    info_path = os.path.join(args.output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"Metadata saved to {info_path}")

    # Save ID mappings
    import pickle
    mapping = {'user2id': {str(k): v for k, v in user2id.items()},
               'item2id': {str(k): v for k, v in item2id.items()}}
    with open(os.path.join(args.output_dir, 'id_mapping.pkl'), 'wb') as f:
        pickle.dump(mapping, f)

    print("\nDone! Yelp LLM dataset with paper-aligned OOD split created.")


if __name__ == '__main__':
    main()
