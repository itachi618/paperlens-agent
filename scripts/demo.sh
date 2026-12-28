#!/usr/bin/env bash
# End-to-end offline demo: ingest -> ask -> abstain -> compare -> eval.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python3 -m paperlens.cli ingest --corpus data/sample
echo
python3 -m paperlens.cli ask "How do point clicks correct 3D segmentation mistakes?"
echo
python3 -m paperlens.cli ask "煤矿井下低光照图像增强如何帮助缺陷检测？"
echo
python3 -m paperlens.cli ask "What is the best recipe for sourdough bread?"
echo
python3 -m paperlens.cli compare interactive-3d-medical-segmentation pet-lesion-segmentation
echo
python3 -m paperlens.cli eval --corpus data/sample --queries data/eval_queries.json
