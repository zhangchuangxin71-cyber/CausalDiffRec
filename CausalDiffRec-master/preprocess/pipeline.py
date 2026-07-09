#!/usr/bin/env python
"""
End-to-end Phase 1 Pipeline: LLM Causal Reasoning -> Anchors -> Edge Scores.

This script orchestrates all preprocessing steps for the semantic-guided
causal diffusion framework:

  1. Extract causal attributes via CoT prompting (llm_causal_reasoning.py)
  2. Build fixed semantic anchors (build_llm_anchors.py)
  3. Compute LLM-guided edge reliability scores (compute_edge_scores.py)

Output files (in output_dir):
  - llm_causal_attrs.json      : structured causal attributes per item
  - llm_semantic_anchors.pt    : [N, anchor_dim] fixed anchor vectors
  - llm_edge_scores.npz        : sparse [num_users, num_items] edge scores

Usage:
  # Quick test on small subset
  python preprocess/pipeline.py --max_items 50 --output_dir ./dataset/yelp_llm_test

  # Full pipeline
  python preprocess/pipeline.py --output_dir ./dataset/yelp_llm
"""

import os
import sys
import json
import argparse
import pickle
from collections import defaultdict


def get_script_dir():
    return os.path.dirname(os.path.abspath(__file__))


def run_step(name, cmd_args):
    """Run a preprocessing step and check for errors."""
    import subprocess
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")
    print(f"Command: python {' '.join(cmd_args)}")

    result = subprocess.run(
        [sys.executable] + cmd_args,
        cwd=os.path.join(get_script_dir(), '..'),
    )

    if result.returncode != 0:
        print(f"ERROR: Step '{name}' failed with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"Step '{name}' completed successfully.")


def build_item_descriptions_heuristic(id_mapping_path, dataset_info_path):
    """
    Build approximate item descriptions from available data.
    When business.json is not available, use heuristics based on
    Yelp item ID patterns and categories.
    """
    with open(id_mapping_path, 'rb') as f:
        mapping = pickle.load(f)

    with open(dataset_info_path, 'r') as f:
        info = json.load(f)

    num_items = info.get('num_items', 0)
    id_to_biz = {}
    for k, v in mapping.get('item2id', {}).items():
        id_to_biz[v] = k

    descriptions = {}
    for item_idx in range(num_items):
        biz_id = id_to_biz.get(item_idx, f'unknown_{item_idx}')
        desc = f"Name: Business_{item_idx} | Categories: Restaurant | Location: Yelp Area | Rating: 4.0/5, 100 reviews | Relevant factors: food quality, service, price, ambiance"
        descriptions[str(item_idx)] = desc

    return descriptions


def main():
    parser = argparse.ArgumentParser(
        description='Phase 1: LLM Causal Reasoning Pipeline'
    )
    parser.add_argument('--model_path', type=str,
                        default='/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/Qwen2-1.5B-Instruct')
    parser.add_argument('--dataset_name', type=str, default='yelp_llm',
                        help='Dataset name (subdirectory under ./dataset/)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: ./dataset/<dataset_name>/)')
    parser.add_argument('--max_items', type=int, default=None,
                        help='Max items for CoT reasoning (None=all, use small number for testing)')
    parser.add_argument('--anchor_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for CoT generation')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip_cot', action='store_true',
                        help='Skip CoT reasoning (use heuristic attributes only)')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    # Resolve paths
    base_dir = os.path.join(get_script_dir(), '..')
    dataset_dir = args.output_dir or os.path.join(base_dir, 'dataset', args.dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    id_mapping_path = os.path.join(dataset_dir, 'id_mapping.pkl')
    dataset_info_path = os.path.join(dataset_dir, 'dataset_info.json')
    train_graph_path = os.path.join(dataset_dir, f'{args.dataset_name}_train.bin')
    causal_attrs_path = os.path.join(dataset_dir, 'llm_causal_attrs.json')
    anchors_path = os.path.join(dataset_dir, 'llm_semantic_anchors.pt')
    edge_scores_path = os.path.join(dataset_dir, 'llm_edge_scores.npz')

    # Validate inputs
    for path, name in [(id_mapping_path, 'ID mapping'),
                        (dataset_info_path, 'dataset info'),
                        (train_graph_path, 'train graph')]:
        if not os.path.exists(path):
            print(f"WARNING: {name} not found at {path}")
            print("Some steps may fail. Continuing anyway...")

    print(f"Pipeline configuration:")
    print(f"  Dataset dir: {dataset_dir}")
    print(f"  Model path: {args.model_path}")
    print(f"  Max items: {args.max_items or 'ALL'}")
    print(f"  Anchor dim: {args.anchor_dim}")
    print(f"  Skip CoT: {args.skip_cot}")

    # ------------------------------------------------------------------
    # Step 1: Build item descriptions (heuristic, no business.json needed)
    # ------------------------------------------------------------------
    if not args.skip_cot and not os.path.exists(causal_attrs_path):
        print("\nStep 1a: Building item descriptions...")
        if os.path.exists(id_mapping_path) and os.path.exists(dataset_info_path):
            item_descs = build_item_descriptions_heuristic(
                id_mapping_path, dataset_info_path
            )
            print(f"Built {len(item_descs)} item descriptions (heuristic mode)")
        else:
            print("WARNING: Cannot build descriptions without id_mapping and dataset_info")
            print("Proceeding with CoT step anyway (it will use built-in fallbacks)...")

    # ------------------------------------------------------------------
    # Step 2: CoT causal reasoning
    # ------------------------------------------------------------------
    if not args.skip_cot and not os.path.exists(causal_attrs_path):
        cot_args = [
            os.path.join(get_script_dir(), 'llm_causal_reasoning.py'),
            '--model_path', args.model_path,
            '--id_mapping_path', id_mapping_path,
            '--dataset_info_path', dataset_info_path,
            '--output_path', causal_attrs_path,
            '--batch_size', str(args.batch_size),
            '--device', args.device,
        ]
        if args.max_items:
            cot_args += ['--max_items', str(args.max_items)]
        run_step('CoT Causal Reasoning', cot_args)
    elif os.path.exists(causal_attrs_path):
        print(f"\nStep 2: Causal attrs already exist at {causal_attrs_path}, skipping CoT")
    else:
        print(f"\nStep 2: Skipping CoT (--skip_cot set)")

    # ------------------------------------------------------------------
    # Step 3: Build fixed semantic anchors
    # ------------------------------------------------------------------
    if not os.path.exists(anchors_path):
        anchor_args = [
            os.path.join(get_script_dir(), 'build_llm_anchors.py'),
            '--causal_attrs_path', causal_attrs_path,
            '--dataset_info_path', dataset_info_path,
            '--train_graph_path', train_graph_path,
            '--output_path', anchors_path,
            '--anchor_dim', str(args.anchor_dim),
            '--seed', str(args.seed),
        ]
        run_step('Build Semantic Anchors', anchor_args)
    else:
        print(f"\nStep 3: Anchors already exist at {anchors_path}, skipping")

    # ------------------------------------------------------------------
    # Step 4: Compute edge scores
    # ------------------------------------------------------------------
    if not os.path.exists(edge_scores_path):
        edge_args = [
            os.path.join(get_script_dir(), 'compute_edge_scores.py'),
            '--anchor_path', anchors_path,
            '--dataset_info_path', dataset_info_path,
            '--train_graph_path', train_graph_path,
            '--output_path', edge_scores_path,
        ]
        run_step('Compute Edge Scores', edge_args)
    else:
        print(f"\nStep 4: Edge scores already exist at {edge_scores_path}, skipping")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("PHASE 1 PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"Output files in {dataset_dir}/:")
    for f in [causal_attrs_path, anchors_path, edge_scores_path]:
        if os.path.exists(f):
            size_mb = os.path.getsize(f) / (1024 * 1024)
            print(f"  {os.path.basename(f):40s} {size_mb:8.2f} MB")
        else:
            print(f"  {os.path.basename(f):40s} MISSING")
    print(f"\nReady for Phase 2 training with --use_llm_anchors")


if __name__ == '__main__':
    main()
