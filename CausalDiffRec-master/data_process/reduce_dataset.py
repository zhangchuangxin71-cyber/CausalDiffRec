"""
Reduce dataset size by filtering high-activity users.
Preserves original features from the full graph.
"""
import dgl
import torch
import numpy as np
from collections import Counter
import argparse
import os
import glob

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='yelp2018')
parser.add_argument('--min_user_inter', type=int, default=50)
parser.add_argument('--min_item_inter', type=int, default=1)
args = parser.parse_args()

BASE = f'/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master/dataset/{args.dataset}'
OUT_DIR = f'/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master/dataset/{args.dataset}_small'
os.makedirs(OUT_DIR, exist_ok=True)

prefix = args.dataset.split('2018')[0] if '2018' in args.dataset else args.dataset
train_path = glob.glob(f'{BASE}/*train*')[0]
test_path = glob.glob(f'{BASE}/*test*')[0]
train_g = dgl.load_graphs(train_path)[0][0]
test_g = dgl.load_graphs(test_path)[0][0]
orig_features = train_g.ndata['feat']
orig_feat_dim = orig_features.shape[1]

print(f"Original: {train_g.number_of_nodes()} nodes, {train_g.number_of_edges()} train edges")

src, dst = train_g.edges()
src_np, dst_np = src.numpy(), dst.numpy()
user_deg = Counter(src_np.tolist())
item_deg = Counter(dst_np.tolist())

keep_users = set(u for u, d in user_deg.items() if d >= args.min_user_inter)

keep_items = set()
for s, d in zip(src_np, dst_np):
    if s in keep_users and item_deg[d] >= args.min_item_inter:
        keep_items.add(int(d))

print(f"Users kept: {len(keep_users)}, Items kept: {len(keep_items)}")

def filter_graph(g, keep_users, keep_items):
    src, dst = g.edges()
    src_np, dst_np = src.numpy(), dst.numpy()
    mask = np.array([(int(s) in keep_users and int(d) in keep_items) for s, d in zip(src_np, dst_np)])
    filtered_src = src_np[mask]
    filtered_dst = dst_np[mask]

    user_list = sorted(keep_users)
    item_list = sorted(keep_items)
    user_map = {old: new for new, old in enumerate(user_list)}
    item_map = {old: new + len(user_list) for new, old in enumerate(item_list)}

    new_src = torch.tensor([user_map[int(s)] for s in filtered_src], dtype=torch.long)
    new_dst = torch.tensor([item_map[int(d)] for d in filtered_dst], dtype=torch.long)

    num_nodes = len(user_list) + len(item_list)
    new_g = dgl.graph((new_src, new_dst), num_nodes=num_nodes)

    # Preserve original features
    kept_indices = user_list + item_list
    feat = orig_features[torch.tensor(kept_indices)]
    new_g.ndata['feat'] = feat

    return new_g

train_new = filter_graph(train_g, keep_users, keep_items)
test_new = filter_graph(test_g, keep_users, keep_items)

print(f"Reduced: {train_new.number_of_nodes()} nodes, {train_new.number_of_edges()} train edges, {test_new.number_of_edges()} test edges")

dgl.save_graphs(f'{OUT_DIR}/{prefix}_train_data.bin', train_new)
dgl.save_graphs(f'{OUT_DIR}/{prefix}_test_data.bin', test_new)
print(f"Saved to {OUT_DIR}/")
