#!/bin/bash
# Tool-failure robustness on the 300-question subset: a second MCP server fails 30% of web_search calls
# (the training-time error sentence, so the model has seen this output before), with and without transparent retries.
#   bash eval/robustness.sh [agent]        (default ssqa-sft; needs the vLLM server and runs/<agent>_test for the baseline)
set -e
cd "$(dirname "$0")/.."
A=${1:-ssqa-sft}
PY=~/venvs/agent/bin/python
if ! curl -s localhost:8766/stats >/dev/null; then
  tmux new -d -s mcp-fault "$PY -m mcp_server.server --port 8766 --fault-rate 0.3 --fault-mode error --seed 1 2>&1 | tee runs/mcp-fault.log"
  for i in $(seq 1 30); do curl -s localhost:8766/stats >/dev/null && break; sleep 1; done
fi
for R in 0 2; do
  OUT=runs/${A}_fault30_retry$R
  $PY -m eval.run_eval --agent $A --data data/ssqa_test.jsonl --ids data/ssqa_test_300.ids --out $OUT \
      --mcp-url http://127.0.0.1:8766/mcp --tool-retries $R --concurrency 64 2>&1 | grep -v "Warn\|PyTorch" | tail -1
  $PY -m eval.score $OUT --max-judge-cost 0.3 2>&1 | grep -v "Warn\|PyTorch" | head -2
done
curl -s localhost:8766/stats; echo
$PY -m eval.compare runs/${A}_test runs/${A}_fault30_retry0 runs/${A}_fault30_retry2 --ids data/ssqa_test_300.ids \
    --csv runs/robustness_${A}.csv 2>&1 | grep -v "Warn\|PyTorch"
