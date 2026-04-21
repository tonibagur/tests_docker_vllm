#!/bin/bash

# Stress test para vLLM - mide batch size máximo y throughput

HOST="${1:-localhost}"
PORT="${2:-8000}"
MODEL="${3:-Qwen/Qwen3.6-35B-A3B-FP8}"
CONCURRENT="${4:-1000}"      # Peticiones concurrentes
TOTAL="${5:-10000}"           # Total de peticiones
PROMPT="Explica brevemente qué es la inteligencia artificial en 3 frases."

echo "=== vLLM Stress Test ==="
echo "Host: $HOST:$PORT"
echo "Modelo: $MODEL"
echo "Concurrentes: $CONCURRENT"
echo "Total: $TOTAL"
echo ""

# Verificar que el servidor está activo
if ! curl -s "http://$HOST:$PORT/health" > /dev/null; then
    echo "Error: Servidor no disponible en http://$HOST:$PORT"
    exit 1
fi

echo "=== Métricas iniciales ==="
curl -s "http://$HOST:$PORT/metrics" 2>/dev/null | grep -E "running|waiting|cache_usage" | grep -v "^#"
echo ""

# Función para una petición
do_request() {
    local id=$1
    local start=$(date +%s.%N)

    response=$(curl -s "http://$HOST:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$MODEL"'",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "'"$PROMPT"'"}]
        }' 2>/dev/null)

    local end=$(date +%s.%N)
    local duration=$(echo "$end - $start" | bc)

    # Extraer tokens generados
    local tokens=$(echo "$response" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens',0))" 2>/dev/null || echo "0")

    echo "$id,$duration,$tokens"
}

export -f do_request
export HOST PORT MODEL PROMPT

echo "=== Lanzando $TOTAL peticiones ($CONCURRENT concurrentes) ==="
echo ""

# Archivo temporal para resultados
RESULTS=$(mktemp)

# Lanzar peticiones con GNU parallel o xargs
START_TIME=$(date +%s.%N)

if command -v parallel &> /dev/null; then
    seq 1 $TOTAL | parallel -j $CONCURRENT "do_request {}" > "$RESULTS"
else
    # Fallback con xargs
    seq 1 $TOTAL | xargs -P $CONCURRENT -I {} bash -c 'do_request "$@"' _ {} > "$RESULTS"
fi

END_TIME=$(date +%s.%N)
TOTAL_TIME=$(echo "$END_TIME - $START_TIME" | bc)

echo ""
echo "=== Resultados ==="

# Calcular estadísticas
COMPLETED=$(wc -l < "$RESULTS")
AVG_LATENCY=$(awk -F',' '{sum+=$2} END {printf "%.2f", sum/NR}' "$RESULTS")
MIN_LATENCY=$(awk -F',' 'NR==1||$2<min{min=$2} END {printf "%.2f", min}' "$RESULTS")
MAX_LATENCY=$(awk -F',' 'NR==1||$2>max{max=$2} END {printf "%.2f", max}' "$RESULTS")
TOTAL_TOKENS=$(awk -F',' '{sum+=$3} END {print sum}' "$RESULTS")
THROUGHPUT=$(echo "scale=2; $COMPLETED / $TOTAL_TIME" | bc)
TOKENS_PER_SEC=$(echo "scale=2; $TOTAL_TOKENS / $TOTAL_TIME" | bc)

echo "Peticiones completadas: $COMPLETED / $TOTAL"
echo "Tiempo total: ${TOTAL_TIME}s"
echo "Throughput: $THROUGHPUT req/s"
echo "Tokens generados: $TOTAL_TOKENS"
echo "Tokens/segundo: $TOKENS_PER_SEC"
echo ""
echo "Latencia (segundos):"
echo "  Min: ${MIN_LATENCY}s"
echo "  Avg: ${AVG_LATENCY}s"
echo "  Max: ${MAX_LATENCY}s"
echo ""

echo "=== Métricas finales ==="
curl -s "http://$HOST:$PORT/metrics" 2>/dev/null | grep -E "running|waiting|cache_usage|preemption" | grep -v "^#"

# Limpiar
rm -f "$RESULTS"

echo ""
echo "=== Test completado ==="
