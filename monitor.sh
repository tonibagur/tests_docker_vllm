#!/bin/bash

# Monitor en tiempo real de vLLM

HOST="${1:-localhost}"
PORT="${2:-8000}"
INTERVAL="${3:-1}"

echo "=== vLLM Monitor (Ctrl+C para salir) ==="
echo "Actualizando cada ${INTERVAL}s..."
echo ""

while true; do
    clear
    echo "=== vLLM Monitor - $(date '+%H:%M:%S') ==="
    echo ""

    # Métricas del servidor
    metrics=$(curl -s "http://$HOST:$PORT/metrics" 2>/dev/null)

    if [ -z "$metrics" ]; then
        echo "Error: No se puede conectar a http://$HOST:$PORT"
        sleep $INTERVAL
        continue
    fi

    running=$(echo "$metrics" | grep "vllm:num_requests_running{" | grep -v "^#" | awk '{print $2}')
    waiting=$(echo "$metrics" | grep "vllm:num_requests_waiting{" | grep -v "^#" | awk '{print $2}')
    cache=$(echo "$metrics" | grep "vllm:gpu_cache_usage_perc{" | grep -v "^#" | awk '{print $2}')
    preemptions=$(echo "$metrics" | grep "vllm:num_preemptions_total{" | grep -v "^#" | awk '{print $2}')
    prompt_tps=$(echo "$metrics" | grep "vllm:prompt_tokens_total{" | grep -v "^#" | awk '{print $2}')
    gen_tps=$(echo "$metrics" | grep "vllm:generation_tokens_total{" | grep -v "^#" | awk '{print $2}')

    # Mostrar métricas
    printf "%-25s %s\n" "Requests running:" "${running:-0}"
    printf "%-25s %s\n" "Requests waiting:" "${waiting:-0}"
    printf "%-25s %s%%\n" "KV Cache usage:" "$(echo "${cache:-0} * 100" | bc 2>/dev/null || echo ${cache:-0})"
    printf "%-25s %s\n" "Preemptions:" "${preemptions:-0}"
    echo ""
    printf "%-25s %s\n" "Prompt tokens total:" "${prompt_tps:-0}"
    printf "%-25s %s\n" "Generated tokens total:" "${gen_tps:-0}"

    echo ""
    echo "--- GPU Memory ---"
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | while read line; do
        gpu=$(echo $line | cut -d',' -f1)
        used=$(echo $line | cut -d',' -f2 | tr -d ' ')
        total=$(echo $line | cut -d',' -f3 | tr -d ' ')
        util=$(echo $line | cut -d',' -f4 | tr -d ' ')
        pct=$(echo "scale=1; $used * 100 / $total" | bc)
        printf "GPU %s: %5s/%5s MiB (%s%%) | Util: %s%%\n" "$gpu" "$used" "$total" "$pct" "$util"
    done

    sleep $INTERVAL
done
