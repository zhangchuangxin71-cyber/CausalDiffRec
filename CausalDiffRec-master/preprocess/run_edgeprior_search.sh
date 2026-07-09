#!/bin/bash
# Fine-grained search: keep EdgePrior, weaken/remove L_sem_cons
# Focus around generator_prior_strength=0.1
#
# Usage:
#   bash preprocess/run_edgeprior_search.sh
#
# Logs: logs/edgeprior_search/l{lambda}_p{prior}.log

set -euo pipefail

BASE_DIR="/media/p520/4CDA9611DA95F782/file/ZCX/base/yuanwendaima/CausalDiffRec-master"
DATASET="yelp_llm_old_resplit"
ENV_NAME="zpp1"
EPOCHS=25
LR=0.1
GPU=0

DATA_DIR="${BASE_DIR}/dataset/${DATASET}"
LOG_DIR="${BASE_DIR}/logs/edgeprior_search"
ANCHOR="${DATA_DIR}/llm_semantic_anchors_real.pt"
EDGE="${DATA_DIR}/llm_edge_scores_real.npz"

mkdir -p "$LOG_DIR"

# lambda_sem_cons  generator_prior_strength
CONFIGS=(
    "0.00 0.05"
    "0.00 0.10"
    "0.00 0.15"
    "0.01 0.10"
    "0.02 0.10"
    "0.03 0.10"
    "0.01 0.05"
    "0.01 0.15"
)

echo "=============================================="
echo "EdgePrior fine search (weak/no L_sem)"
echo "Dataset: ${DATASET}  Epochs: ${EPOCHS}"
echo "Logs -> ${LOG_DIR}"
echo "=============================================="

cd "$BASE_DIR"

for cfg in "${CONFIGS[@]}"; do
    LAMBDA=$(echo "$cfg" | awk '{print $1}')
    PRIOR=$(echo "$cfg" | awk '{print $2}')
    LTAG=$(echo "$LAMBDA" | sed 's/\.//')
    PTAG=$(echo "$PRIOR" | sed 's/\.//')
    LOGFILE="${LOG_DIR}/l${LTAG}_p${PTAG}.log"

    if [[ -f "$LOGFILE" ]] && grep -q "FINAL EVALUATION" "$LOGFILE" 2>/dev/null; then
        echo "[SKIP] lambda=${LAMBDA} prior=${PRIOR} (done)"
        continue
    fi

    echo ""
    echo ">>> lambda_sem_cons=${LAMBDA}  generator_prior_strength=${PRIOR}"
    echo "    Log: ${LOGFILE}"

    PYTHONUNBUFFERED=1 conda run -n "$ENV_NAME" --no-capture-output python -u train.py \
        --dataset "$DATASET" \
        --use_llm_anchors \
        --epochs "$EPOCHS" \
        --gpu_id "$GPU" \
        --learning_rate "$LR" \
        --llm_anchor_path "$ANCHOR" \
        --llm_edge_score_path "$EDGE" \
        --lambda_sem_cons "$LAMBDA" \
        --generator_prior_strength "$PRIOR" \
        2>&1 | tee "$LOGFILE"
done

# --- summary ---
SUMMARY="${LOG_DIR}/summary.txt"
{
    echo "EdgePrior Fine Search Summary"
    echo "Dataset: ${DATASET}  Epochs: ${EPOCHS}  Date: $(date '+%Y-%m-%d %H:%M')"
    echo "Baseline reference: Val HR@20=0.02372  NDCG@20=0.01467"
    echo ""
    printf "%-12s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
        "Config" "Val_HR@20" "Val_NDCG@20" "BestEp" "IID_HR@20" "OOD_HR@20"
    printf "%-12s-+-%-10s-+-%-10s-+-%-7s-+-%-10s-+-%-10s\n" \
        "------------" "----------" "----------" "-------" "----------" "----------"

    best_hr=0
    best_cfg=""

    for cfg in "${CONFIGS[@]}"; do
        LAMBDA=$(echo "$cfg" | awk '{print $1}')
        PRIOR=$(echo "$cfg" | awk '{print $2}')
        LTAG=$(echo "$LAMBDA" | sed 's/\.//')
        PTAG=$(echo "$PRIOR" | sed 's/\.//')
        LOGFILE="${LOG_DIR}/l${LTAG}_p${PTAG}.log"
        TAG="λ=${LAMBDA},p=${PRIOR}"

        if [[ ! -f "$LOGFILE" ]]; then
            printf "%-12s | %-10s | %-10s | %-7s | %-10s | %-10s\n" "$TAG" "NA" "NA" "NA" "NA" "NA"
            continue
        fi

        val_hr=$(awk '/^Top 20$/{f=1;next} f&&/Hit Ratio/{gsub(/ /,"",$2); print $2; exit}' "$LOGFILE")
        val_ndcg=$(awk '/^Top 20$/{f=1;next} f&&/NDCG/{gsub(/ /,"",$2); print $2; exit}' "$LOGFILE")
        best_ep=$(grep 'Reloading best model' "$LOGFILE" | tail -1 | sed -n 's/.*epoch \([0-9]*\).*/\1/p')
        iid_hr=$(awk '/FINAL EVALUATION/{f=1} f&&/Hit Ratio:/{hr=$2} f&&/NDCG:/{if(!done){nd=$2; done=1}} END{gsub(/ /,"",hr); print hr}' "$LOGFILE")
        ood_hr=$(awk '/FINAL EVALUATION/{f=1;iid=0} f&&/IID Test/{iid=1} f&&/OOD Test/{iid=0} f&&iid==0&&/Hit Ratio:/{hr=$2} END{gsub(/ /,"",hr); print hr}' "$LOGFILE")

        printf "%-12s | %-10s | %-10s | %-7s | %-10s | %-10s\n" \
            "$TAG" "${val_hr:-NA}" "${val_ndcg:-NA}" "${best_ep:-NA}" "${iid_hr:-NA}" "${ood_hr:-NA}"

        if [[ -n "${val_hr:-}" ]] && awk "BEGIN{exit !($val_hr > $best_hr)}"; then
            best_hr=$val_hr
            best_cfg="$TAG"
        fi
    done

    echo ""
    echo "Best config: ${best_cfg:-none}  (Val HR@20=${best_hr})"
    delta=$(awk "BEGIN{printf \"%.4f\", $best_hr - 0.02372}")
    echo "Gap vs Baseline (0.02372): ${delta}"
} | tee "$SUMMARY"

echo ""
echo "Done. Summary -> ${SUMMARY}"
