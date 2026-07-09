#!/bin/bash
# Phase 2 Next Steps: cross-dataset validation
#
# Hypothesis: LLM anchors help more when collaborative signal is weaker.
#   - douban_llm (sparse, feat-embed anchors) — expect positive signal
#   - yelp_llm full (larger, qwen-emb centered anchors) — expect near-baseline
#
# Configs use best hyperparams from edgeprior search: λ=0.01, p=0.05
# Also test edge-only (λ=0) and doc-reported douban config (λ=0.05, p=0.1)
#
# Usage:
#   bash preprocess/run_next_steps.sh          # all experiments
#   bash preprocess/run_next_steps.sh D0 Y0    # selected only
#
# Logs: logs/next_steps/<tag>.log
# Summary: logs/next_steps/summary.txt

set -euo pipefail

BASE_DIR="/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master"
ENV_NAME="zpp1"
EPOCHS=25
LR=0.1
GPU=0
LOG_DIR="${BASE_DIR}/logs/next_steps"
mkdir -p "$LOG_DIR"

cd "$BASE_DIR"

# --- helpers ---
run_train() {
    local tag="$1"
    shift
    local logfile="${LOG_DIR}/${tag}.log"

    if [[ -f "$logfile" ]] && grep -q "FINAL EVALUATION" "$logfile" 2>/dev/null; then
        echo "[SKIP] ${tag} (already done)"
        return 0
    fi

    echo ""
    echo "=============================================="
    echo ">>> ${tag}"
    echo "    Log: ${logfile}"
    echo "=============================================="

    PYTHONUNBUFFERED=1 conda run -n "$ENV_NAME" --no-capture-output python -u train.py \
        --epochs "$EPOCHS" --gpu_id "$GPU" --learning_rate "$LR" \
        "$@" 2>&1 | tee "$logfile"
}

extract_val_hr20() {
    awk '/^Top 20$/{f=1;next} f&&/Hit Ratio/{gsub(/ /,"",$2); print $2; exit}' "$1"
}
extract_val_ndcg20() {
    awk '/^Top 20$/{f=1;next} f&&/NDCG/{gsub(/ /,"",$2); print $2; exit}' "$1"
}
extract_iid_hr20() {
    awk '/FINAL EVALUATION/{f=1} f&&/Hit Ratio:/{hr=$2; c++} c==1{gsub(/ /,"",hr); print hr; exit}' "$1"
}
extract_ood_hr20() {
    awk '/OOD Test/{ood=1} ood&&/Hit Ratio:/{gsub(/ /,"",$2); print $2; exit}' "$1"
}
extract_best_ep() {
    grep 'Reloading best model' "$1" | tail -1 | sed -n 's/.*epoch \([0-9]*\).*/\1/p'
}

should_run() {
    local tag="$1"
    [[ ${#SELECTED[@]} -eq 0 ]] && return 0
    for s in "${SELECTED[@]}"; do [[ "$s" == "$tag" ]] && return 0; done
    return 1
}

# --- experiment runners ---
run_D0() {
    run_train "D0_douban_baseline" \
        --dataset douban_llm --no_semantic
}

run_D1() {
    run_train "D1_douban_feat_best" \
        --dataset douban_llm --use_llm_anchors \
        --llm_anchor_path "./dataset/douban_llm/llm_semantic_anchors_feat_centered.pt" \
        --llm_edge_score_path "./dataset/douban_llm/llm_edge_scores_feat_centered.npz" \
        --lambda_sem_cons 0.01 --generator_prior_strength 0.05
}

run_D2() {
    run_train "D2_douban_feat_doc" \
        --dataset douban_llm --use_llm_anchors \
        --llm_anchor_path "./dataset/douban_llm/llm_semantic_anchors_feat_centered.pt" \
        --llm_edge_score_path "./dataset/douban_llm/llm_edge_scores_feat_centered.npz" \
        --lambda_sem_cons 0.05 --generator_prior_strength 0.1
}

run_D3() {
    run_train "D3_douban_edge_only" \
        --dataset douban_llm --use_llm_anchors \
        --llm_anchor_path "./dataset/douban_llm/llm_semantic_anchors_feat_centered.pt" \
        --llm_edge_score_path "./dataset/douban_llm/llm_edge_scores_feat_centered.npz" \
        --lambda_sem_cons 0 --generator_prior_strength 0.05
}

run_Y0() {
    run_train "Y0_yelp_full_baseline" \
        --dataset yelp_llm --no_semantic
}

run_Y1() {
    run_train "Y1_yelp_qwen_best" \
        --dataset yelp_llm --use_llm_anchors \
        --llm_anchor_path "./dataset/yelp_llm/llm_semantic_anchors_qwen_emb_centered.pt" \
        --llm_edge_score_path "./dataset/yelp_llm/llm_edge_scores_qwen_emb_centered.npz" \
        --lambda_sem_cons 0.01 --generator_prior_strength 0.05
}

run_Y2() {
    run_train "Y2_yelp_edge_only" \
        --dataset yelp_llm --use_llm_anchors \
        --llm_anchor_path "./dataset/yelp_llm/llm_semantic_anchors_qwen_emb_centered.pt" \
        --llm_edge_score_path "./dataset/yelp_llm/llm_edge_scores_qwen_emb_centered.npz" \
        --lambda_sem_cons 0 --generator_prior_strength 0.05
}

# --- parse selection ---
SELECTED=("$@")

echo "Phase 2 Next Steps Experiments"
echo "  douban_llm (sparse) + yelp_llm (full)"
echo "  Epochs=${EPOCHS}  Logs -> ${LOG_DIR}"
echo ""

for tag in D0 D1 D2 D3 Y0 Y1 Y2; do
    should_run "$tag" && "run_${tag}"
done

# --- summary ---
SUMMARY="${LOG_DIR}/summary.txt"
{
    echo "Phase 2 Next Steps Summary"
    echo "Date: $(date '+%Y-%m-%d %H:%M')  Epochs: ${EPOCHS}"
    echo ""
    printf "%-28s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
        "Experiment" "Val_HR@20" "Val_NDCG@20" "BestEp" "IID_HR@20" "OOD_HR@20"
    printf "%-28s-+-%-10s-+-%-10s-+-%-7s-+-%-10s-+-%-10s\n" \
        "----------------------------" "----------" "----------" "-------" "----------" "----------"

    declare -A DESC=(
        [D0_douban_baseline]="D0 douban baseline"
        [D1_douban_feat_best]="D1 douban λ=0.01 p=0.05"
        [D2_douban_feat_doc]="D2 douban λ=0.05 p=0.1"
        [D3_douban_edge_only]="D3 douban edge-only"
        [Y0_yelp_full_baseline]="Y0 yelp-full baseline"
        [Y1_yelp_qwen_best]="Y1 yelp λ=0.01 p=0.05"
        [Y2_yelp_edge_only]="Y2 yelp edge-only"
    )

    for key in D0_douban_baseline D1_douban_feat_best D2_douban_feat_doc D3_douban_edge_only \
               Y0_yelp_full_baseline Y1_yelp_qwen_best Y2_yelp_edge_only; do
        logfile="${LOG_DIR}/${key}.log"
        if [[ -f "$logfile" ]]; then
            vhr=$(extract_val_hr20 "$logfile")
            vnd=$(extract_val_ndcg20 "$logfile")
            ep=$(extract_best_ep "$logfile")
            iid=$(extract_iid_hr20 "$logfile")
            ood=$(extract_ood_hr20 "$logfile")
        else
            vhr=vnd=ep=iid=ood="NA"
        fi
        printf "%-28s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
            "${DESC[$key]}" "${vhr:-NA}" "${vnd:-NA}" "${ep:-NA}" "${iid:-NA}" "${ood:-NA}"
    done

    echo ""
    echo "Compare:"
    echo "  D1/D2/D3 vs D0  -> LLM value on sparse douban"
    echo "  Y1/Y2 vs Y0     -> LLM value on full yelp"
    echo "  D3 vs D1        -> L_sem effect on douban"
    echo "  Y2 vs Y1        -> L_sem effect on yelp full"
} | tee "$SUMMARY"

echo ""
echo "Done. Summary -> ${SUMMARY}"
