#!/usr/bin/env bash
#SBATCH --job-name=lyrics-dataset
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00
#SBATCH --output=dataset-%j.log
#SBATCH --gres=gpu:full96gb-large:1
#SBATCH --partition=large-llm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Add your cluster's module loads or environment activation here if needed.
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_NUM_PARALLEL=8

ollama serve > "ollama-${SLURM_JOB_ID}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

# Allow up to 60 seconds for the server to start.
for attempt in {1..60}; do
    kill -0 "$OLLAMA_PID" 2>/dev/null || {
        echo "Ollama failed to start. Check its log."
        exit 1
    }
    if curl -fsS --max-time 1 http://127.0.0.1:11435/api/tags >/dev/null; then
        python -u main.py
        exit 0
    fi
    sleep 1
done

echo "Ollama did not become ready."
exit 1