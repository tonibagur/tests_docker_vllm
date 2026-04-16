#!/bin/bash

# Script para lanzar Qwen3.5-27B con vLLM y probar la API de Anthropic
# Configurado para 2x RTX 3090 (48GB VRAM total)
# Usa la versión GPTQ-Int4 para optimizar memoria

set -e

#MODEL="unsloth/Qwen3.5-27B-GGUF"
#MODEL="Qwen/Qwen3.5-27B-FP8"  # Requiere RTX 40xx+ (FP8 no soportado en Ampere/3090)
#MODEL="Qwen/Qwen3.5-27B"      # FP16 ~54GB, no cabe en 48GB VRAM
#MODEL="Qwen/Qwen3.5-35B-A3B"  # MoE: 35B total ~70GB FP16, no cabe en 48GB VRAM
MODEL="QuantTrio/Qwen3.5-27B-AWQ"  # AWQ 4-bit ~14GB, ideal para 2x3090
CONTAINER_NAME="vllm-qwen"
PORT=8000

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${YELLOW}=== vLLM Qwen3.5-9B Launcher ===${NC}"
echo ""

# Verificar que Docker está corriendo
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}Error: Docker no está corriendo${NC}"
    exit 1
fi

# Verificar NVIDIA Docker
if ! docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi > /dev/null 2>&1; then
    echo -e "${RED}Error: nvidia-container-toolkit no está instalado o configurado${NC}"
    echo "Instálalo con: sudo apt-get install -y nvidia-container-toolkit && sudo systemctl restart docker"
    exit 1
fi

echo -e "${GREEN}[OK]${NC} Docker y NVIDIA runtime disponibles"

# Detener contenedor anterior si existe
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo -e "${YELLOW}Deteniendo contenedor anterior...${NC}"
    docker stop ${CONTAINER_NAME} 2>/dev/null || true
    docker rm ${CONTAINER_NAME} 2>/dev/null || true
fi

# Crear directorio de cache si no existe
mkdir -p ~/.cache/huggingface

echo -e "${YELLOW}Iniciando vLLM con ${MODEL}...${NC}"
echo "Esto puede tardar varios minutos la primera vez (descarga del modelo ~15GB cuantizado)"
echo ""

# Lanzar contenedor
# Nota: Qwen3.5 usa arquitectura MoE híbrida con cuantización especial
docker run -d \
    --name ${CONTAINER_NAME} \
    --runtime nvidia \
    --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p ${PORT}:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model ${MODEL} \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 32768 \
    --dtype auto \
    --quantization awq \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3

echo -e "${GREEN}[OK]${NC} Contenedor iniciado"
echo ""
echo "Esperando a que el servidor esté listo..."
echo "(Puedes ver los logs con: docker logs -f ${CONTAINER_NAME})"
echo ""

# Esperar a que el servidor esté listo
MAX_WAIT=600  # 10 minutos máximo
WAIT_TIME=0
INTERVAL=10

while [ $WAIT_TIME -lt $MAX_WAIT ]; do
    if curl -s http://localhost:${PORT}/health > /dev/null 2>&1; then
        echo -e "${GREEN}[OK]${NC} Servidor listo!"
        break
    fi

    # Verificar que el contenedor sigue corriendo
    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo -e "${RED}Error: El contenedor se detuvo inesperadamente${NC}"
        echo "Logs:"
        docker logs ${CONTAINER_NAME} --tail 50
        exit 1
    fi

    echo "  Esperando... (${WAIT_TIME}s / ${MAX_WAIT}s)"
    sleep $INTERVAL
    WAIT_TIME=$((WAIT_TIME + INTERVAL))
done

if [ $WAIT_TIME -ge $MAX_WAIT ]; then
    echo -e "${RED}Error: Timeout esperando al servidor${NC}"
    docker logs ${CONTAINER_NAME} --tail 50
    exit 1
fi

echo ""
echo -e "${YELLOW}=== Probando API formato Anthropic ===${NC}"
echo ""

# Test con formato Anthropic
RESPONSE=$(curl -s http://localhost:${PORT}/v1/messages \
    -H "Content-Type: application/json" \
    -H "x-api-key: dummy" \
    -d '{
        "model": "'"${MODEL}"'",
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "Hola, responde brevemente: ¿Cuál es la capital de España?"}
        ]
    }')

echo "Respuesta del servidor:"
echo "$RESPONSE" | python3 -m json.tool 2>/dev/null || echo "$RESPONSE"

echo ""
echo -e "${GREEN}=== Servidor funcionando ===${NC}"
echo ""
echo "Endpoints disponibles:"
echo "  - Anthropic: http://localhost:${PORT}/v1/messages"
echo "  - OpenAI:    http://localhost:${PORT}/v1/chat/completions"
echo "  - Health:    http://localhost:${PORT}/health"
echo ""
echo "Comandos útiles:"
echo "  - Ver logs:      docker logs -f ${CONTAINER_NAME}"
echo "  - Detener:       docker stop ${CONTAINER_NAME}"
echo "  - Reiniciar:     docker restart ${CONTAINER_NAME}"
echo ""

