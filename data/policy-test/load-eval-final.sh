#!/bin/bash
# Run by Shay: switches the live rater (nuance.researchviewer.org) to the step-500 eval batch ctx-eval-rate-final (base, SFT, DPO, GRPO from SFT, GRPO without SFT; greedy actions on the test decisions), with its own ratings file. Clip-to-arm map: data/policy-test/ctx-eval-03-parts/*.arms.json.
# Undo: docker stop nuance-rater && docker rm nuance-rater && docker rename nuance-rater-ctx06 nuance-rater && docker start nuance-rater
set -e
cp -rln /home/shay/CS577-Final/data/batches/ctx-eval-rate-final /home/shay/nuance-rater/data/
docker stop nuance-rater
docker rename nuance-rater nuance-rater-ctx06
docker run -d --name nuance-rater --restart unless-stopped -p 127.0.0.1:5070:5070 \
  -v /home/shay/nuance-rater/data:/data -v /home/shay/nuance-rater/db:/db -v /home/shay/nuance-rater/app:/app \
  nuance-rater gunicorn -w 2 -b 0.0.0.0:5070 --access-logfile - \
  'rater.server:create_app("/data/ctx-eval-rate-final", "/db/ratings-eval-final.db", raters=("Shay",), shared=0)'
