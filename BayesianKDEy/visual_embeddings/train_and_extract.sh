#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

OUT_ROOT="../data"

run_and_collect() {
  local dataset="$1"
  local model="$2"
  local prefix="${dataset}_${model}"
  local outdir="${OUT_ROOT}/${prefix}"

  python train_and_extract.py --dataset "$dataset" --model "$model"

  mkdir -p "$outdir"
  mv -f "${prefix}_train_out.npz" "$outdir/"
  mv -f "${prefix}_val_out.npz" "$outdir/"
  mv -f "${prefix}_test_out.npz" "$outdir/"
  mv -f "info_${prefix}.txt" "$outdir/"

  # The current project layout stores extracted artifacts directly in
  # BayesianKDEy/data/<dataset_model>/ and does not keep the zip bundle.
  rm -f "${prefix}.zip"
}

run_and_collect mnist basiccnn
run_and_collect fashionmnist basiccnn
run_and_collect svhn resnet18
run_and_collect cifar10 resnet18
run_and_collect cifar100 resnet18

