#!/bin/bash
# Minimal ablation study for Phase 2 LLM anchors
#
# Goal: isolate which component hurts/help vs Baseline
#   A0 Baseline        : no semantic at all
#   A1 Full Phase2     : anchors + L_sem + EdgePrior (reference, already run)
#   A2 Anchor-cond     : anchors as diffusion condition only
#   A3 +L_sem          : A2 + semantic consistency loss
#   A4 +EdgePrior      : A2 + LLM-guided graph generator
#   A5 Qwen-emb anchor : bypass CoT bottleneck (weak constraint)
#
# Usage:
#   bash preprocess/run_ablation.sh          # run all missing experiments
#   bash preprocess/run_ablation.sh A0 A3    # run selected groups only
#
# Logs: logs/ablation/<group>.log
# Summary: logs/ablation/summary.txt (auto-generated at end)

set -euo pipefail

BASE_DIR="/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master"
DATASET="yelp_llm_old_resplit"
ENV_NAME="zpp1"
EPOCHS=25
LR=0.1
GPU=0

DATA_DIR="${BASE_DIR}/dataset/${DATASET}"
LOG_DIR="${BASE_DIR}/logs/ablation"
mkdir -p "$LOG_DIR"

ANCHOR_COT="${DATA_DIR}/llm_semantic_anchors_real.pt"
ANCHOR_QWEN="${DATA_DIR}/llm_semantic_anchors_qwen_emb.pt"
EDGE_SCORES="${DATA_DIR}/llm_edge_scores_real.npz"

# Pass empty string to disable edge-score loading (train.py only auto-fills when path is None)
NO_EDGE=""

run_train() {
    local tag="$1"
    shift
    local logfile="${LOG_DIR}/${tag}.log"

    if [[ -f "$logfile" ]] && grep -q "FINAL EVALUATION" "$logfile" 2>/dev/null; then
        echo "[SKIP] ${tag} already completed -> ${logfile}"
        return 0
    fi

    echo ""
    echo "=============================================="
    echo "Running ${tag}"
    echo "Log: ${logfile}"
    echo "=============================================="

    cd "$BASE_DIR"
    PYTHONUNBUFFERED=1 conda run -n "$ENV_NAME" --no-capture-output python -u train.py \
        --dataset "$DATASET" \
        --epochs "$EPOCHS" \
        --gpu_id "$GPU" \
        --learning_rate "$LR" \
        "$@" \
        2>&1 | tee "$logfile"
}

extract_metrics() {
    local logfile="$1"
    if [[ ! -f "$logfile" ]]; then
        echo "MISSING"
        return
    fi
    local val_hr val_ndcg iid_hr iid_ndcg ood_hr ood_ndcg best_ep
    val_hr=$(awk '/^Top 20$/{found=1; next} found && /Hit Ratio/{print $2; exit}' "$logfile")
    val_ndcg=$(awk '/^Top 20$/{found=1; next} found && /NDCG/{print $2; exit}' "$logfile")
    best_ep=$(grep 'Reloading best model' "$logfile" | tail -1 | sed -n 's/.*epoch \([0-9]*\).*/\1/p')
    iid_hr=$(awk '/FINAL EVALUATION/{final=1} final && /Hit Ratio:/{hr=$2} final && /NDCG:/{nd=$2} END{print hr}' "$logfile" | head -1)
    ood_hr=$(awk '/FINAL EVALUATION/{final=1; iid=0} final && /IID Test/{iid=1} final && iid==0 && /Hit Ratio:/{hr=$2} END{print hr}' "$logfile")
    echo "val_hr=${val_hr:-NA} val_ndcg=${val_ndcg:-NA} best_ep=${best_ep:-NA} iid_hr=${iid_hr:-NA} ood_hr=${ood_hr:-NA}"
}

should_run() {
    local tag="$1"
    if [[ $# -eq 1 && "$SELECTED" == "ALL" ]]; then
        return 0
    fi
    for s in "${SELECTED_ARR[@]}"; do
        if [[ "$s" == "$tag" ]]; then
            return 0
        fi
    done
    return 1
}

# --- experiment definitions ---
run_A0() {
    run_train "A0_baseline" --no_semantic
}

run_A1() {
    # Reference: copy from existing hparam log if present
    local ref="${BASE_DIR}/logs/hparam/l005_p01.log"
    local dst="${LOG_DIR}/A1_full_phase2.log"
    if [[ -f "$ref" ]] && [[ ! -f "$dst" ]]; then
        cp "$ref" "$dst"
        echo "[COPY] A1 from existing l005_p01.log"
        return 0
    fi
    run_train "A1_full_phase2" \
        --use_llm_anchors \
        --llm_anchor_path "$ANCHOR_COT" \
        --llm_edge_score_path "$EDGE_SCORES" \
        --lambda_sem_cons 0.05 \
        --generator_prior_strength 0.1
}

run_A2() {
    run_train "A2_anchor_cond_only" \
        --use_llm_anchors \
        --llm_anchor_path "$ANCHOR_COT" \
        --llm_edge_score_path "$NO_EDGE" \
        --lambda_sem_cons 0 \
        --generator_prior_strength 0
}

run_A3() {
    run_train "A3_plus_L_sem" \
        --use_llm_anchors \
        --llm_anchor_path "$ANCHOR_COT" \
        --llm_edge_score_path "$NO_EDGE" \
        --lambda_sem_cons 0.05 \
        --generator_prior_strength 0
}

run_A4() {
    run_train "A4_plus_edge_prior" \
        --use_llm_anchors \
        --llm_anchor_path "$ANCHOR_COT" \
        --llm_edge_score_path "$EDGE_SCORES" \
        --lambda_sem_cons 0 \
        --generator_prior_strength 0.1
}

run_A5() {
    if [[ ! -f "$ANCHOR_QWEN" ]]; then
        echo "[WARN] A5 skipped: ${ANCHOR_QWEN} not found."
        echo "       Run build_qwen_emb_anchors.py first (see docs in script header)."
        return 0
    fi
    run_train "A5_qwen_emb_anchor" \
        --use_llm_anchors \
        --llm_anchor_path "$ANCHOR_QWEN" \
        --llm_edge_score_path "$NO_EDGE" \
        --lambda_sem_cons 0.05 \
        --generator_prior_strength 0
}

# --- parse args ---
SELECTED_ARR=("$@")
if [[ ${#SELECTED_ARR[@]} -eq 0 ]]; then
    SELECTED="ALL"
else
    SELECTED="PARTIAL"
fi

echo "Ablation study on ${DATASET}"
echo "Logs -> ${LOG_DIR}"
echo ""

for tag in A0 A1 A2 A3 A4 A5; do
    if should_run "$tag"; then
        "run_${tag}"
    fi
done

# --- summary ---
SUMMARY="${LOG_DIR}/summary.txt"
{
    echo "CausalDiffRec Phase 2 Ablation Summary"
    echo "Dataset: ${DATASET}  Epochs: ${EPOCHS}  Date: $(date '+%Y-%m-%d %H:%M')"
    echo ""
    printf "%-28s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
        "Experiment" "Val_HR@20" "Val_NDCG@20" "BestEp" "IID_HR@20" "OOD_HR@20"
    printf "%-28s-+-%-10s-+-%-10s-+-%-7s-+-%-10s-+-%-10s\n" \
        "----------------------------" "----------" "----------" "-------" "----------" "----------"

    declare -A DESC=(
        [A0_baseline]="A0 Baseline (no semantic)"
        [A1_full_phase2]="A1 Full Phase2 (ref)"
        [A2_anchor_cond_only]="A2 Anchor cond only"
        [A3_plus_L_sem]="A3 + L_sem_cons"
        [A4_plus_edge_prior]="A4 + EdgePrior"
        [A5_qwen_emb_anchor]="A5 Qwen-emb anchor"
    )

    for key in A0_baseline A1_full_phase2 A2_anchor_cond_only A3_plus_L_sem A4_plus_edge_prior A5_qwen_emb_anchor; do
        logfile="${LOG_DIR}/${key}.log"
        metrics=$(extract_metrics "$logfile")
        val_hr=$(echo "$metrics" | sed -n 's/.*val_hr=\([^ ]*\).*/\1/p')
        val_ndcg=$(echo "$metrics" | sed -n 's/.*val_ndcg=\([^ ]*\).*/\1/p')
        best_ep=$(echo "$metrics" | sed -n 's/.*best_ep=\([^ ]*\).*/\1/p')
        iid_hr=$(echo "$metrics" | sed -n 's/.*iid_hr=\([^ ]*\).*/\1/p')
        ood_hr=$(echo "$metrics" | sed -n 's/.*ood_hr=\([^ ]*\).*/\1/p')
        printf "%-28s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
            "${DESC[$key]}" "$val_hr" "$val_ndcg" "$best_ep" "$iid_hr" "$ood_hr"
    done

    echo ""
    echo "Interpretation:"
    echo "  A3 vs A2  -> L_sem_cons effect"
    echo "  A4 vs A2  -> EdgePrior effect"
    echo "  A1 vs A2  -> combined constraint effect"
    echo "  A5 vs A3  -> CoT anchor vs Qwen embedding anchor"
    echo "  A0 vs *   -> all variants vs baseline"
} | tee "$SUMMARY"

echo ""
echo "Done. Summary written to ${SUMMARY}"
