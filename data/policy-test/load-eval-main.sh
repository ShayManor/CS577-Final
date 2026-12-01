#!/bin/bash
# Run by Shay: switches the live rater (nuance.researchviewer.org) to the 369-clip eval batch (SFT, GRPO seeds 1 and 2, DPO), with its own ratings file.
# Undo: docker stop nuance-rater && docker rename nuance-rater nuance-rater-eval && docker rename nuance-rater-ctx06 nuance-rater && docker start nuance-rater
set -e
cp -rln /home/shay/CS577-Final/data/batches/ctx-eval-rate-main /home/shay/nuance-rater/data/
docker stop nuance-rater
docker rename nuance-rater nuance-rater-ctx06
docker run -d --name nuance-rater --restart unless-stopped -p 127.0.0.1:5070:5070 \
  -v /home/shay/nuance-rater/data:/data -v /home/shay/nuance-rater/db:/db -v /home/shay/nuance-rater/app:/app \
  nuance-rater gunicorn -w 2 -b 0.0.0.0:5070 --access-logfile - \
  'rater.server:create_app("/data/ctx-eval-rate-main", "/db/ratings-eval.db", raters=("Shay",), shared=0)'
