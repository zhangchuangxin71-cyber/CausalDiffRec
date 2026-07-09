#!/bin/bash
# Phase 2 Hyperparameter Search
# Usage: bash preprocess/run_hparam_search.sh

set -e

BASE_DIR="/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master"
DATASET="yelp_llm_old_resplit"
ANCHOR_PATH="${BASE_DIR}/dataset/${DATASET}/llm_semantic_anchors_real.pt"
EDGE_PATH="${BASE_DIR}/dataset/${DATASET}/llm_edge_scores_real.npz"
LOG_DIR="${BASE_DIR}/logs/hparam_search"
ENV_NAME="zpp1"

mkdir -p "$LOG_DIR"

echo "=============================================="
echo "Phase 2 Hyperparameter Search"
echo "=============================================="
echo "Log dir: $LOG_DIR"
echo ""

# =============================================
# Round 1: lambda_sem_cons search (fixed prior_strength=0.3)
# =============================================
echo "========== ROUND 1: lambda search (prior=0.3) =========="

for LAMBDA in 0.01 0.05 0.1; do
    LOGFILE="${LOG_DIR}/lambda_${LAMBDA}_prior_0.3.log"
    echo ""
    echo ">>> lambda=${LAMBDA}, prior=0.3"
    echo "    Log: ${LOGFILE}"

    PYTHONUNBUFFERED=1 conda run -n "$ENV_NAME" --no-capture-output python -u train.py \
        --dataset "$DATASET" \
        --use_llm_anchors \
        --epochs 25 \
        --gpu_id 0 \
        --learning_rate 0.1 \
        --llm_anchor_path "$ANCHOR_PATH" \
        --llm_edge_score_path "$EDGE_PATH" \
        --lambda_sem_cons "$LAMBDA" \
        --generator_prior_strength 0.3 \
        2>&1 | tee "$LOGFILE"

    # Extract key metrics
    echo "    Best val: $(grep 'Best validation result' -A 10 "$LOGFILE" | grep 'Hit Ratio' | tail -1)"
done

echo ""
echo "========== ROUND 1 COMPLETE =========="
echo "Manual: review logs at ${LOG_DIR}/lambda_*_prior_0.3.log"
echo "Pick the best lambda value, then run:"
echo "  BEST_LAMBDA=<value> bash preprocess/run_hparam_search_round2.sh"
