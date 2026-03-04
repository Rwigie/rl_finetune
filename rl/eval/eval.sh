#!/usr/bin/env bash
set -eo pipefail

# Usage:
# ./tools/train_eval.sh <gpuid> <tag> <extra_tag> [eval-only]
#
# gpuid: the gpu to run it on
# tag: the "project" that this run belongs in
# extra-tag: the name of the specific run
# eval-only (optional): if set, skip training and only run evaluation


GPUID="$1"
MODEL_PATH="$2"

# Activate conda environment
source ~/.bashrc
conda activate cmtr

# Train (unless eval-only)
python -m eval.producer.run_rollout \
    --model-folder ${MODEL_PATH} \
    --device-id ${GPUID} \

conda activate cmtr-inference

python -m eval.consumer.run_evaluation \
    --model-folder ${MODEL_PATH} \
    --device-id ${GPUID} \
