#!/bin/bash

# Script para lanzar Qwen3.6-35B-A3B con vLLM
# Configurado para NVIDIA GDX Spark (GB10 Blackwell + Grace ARM64, 128GB memoria unificada)
# Usa imagen NVIDIA NGC con soporte nativo para GB10 (CUDA cap 12.1)
# FP8 habilitado — la imagen NGC incluye kernels CUTLASS optimizados para Blackwell ARM64

set -e

MODEL="Qwen/Qwen3.6-35B-A3B-FP8"
VLLM_IMAGE="nvcr.io/nvidia/vllm:26.03.post1-py3"
CONTAINER_NAME="vllm-qwen"
PORT=8000

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Usar sudo para docker si el usuario no tiene acceso directo
DOCKER="docker"
if ! docker info > /dev/null 2>&1; then
    DOCKER="sudo docker"
fi

echo -e "${YELLOW}=== vLLM Qwen3.6-35B-A3B-FP8 Launcher (GDX Spark) ===${NC}"
echo -e "Imagen: ${VLLM_IMAGE}"
echo ""

# Verificar que Docker está corriendo
if ! $DOCKER info > /dev/null 2>&1; then
    echo -e "${RED}Error: Docker no está corriendo${NC}"
    exit 1
fi

# Verificar NVIDIA Docker
if ! $DOCKER run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi > /dev/null 2>&1; then
    echo -e "${RED}Error: nvidia-container-toolkit no está instalado o configurado${NC}"
    echo "Instálalo con: sudo apt-get install -y nvidia-container-toolkit && sudo systemctl restart docker"
    exit 1
fi

echo -e "${GREEN}[OK]${NC} Docker y NVIDIA runtime disponibles"

# Detener contenedor anterior si existe
if $DOCKER ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo -e "${YELLOW}Deteniendo contenedor anterior...${NC}"
    $DOCKER stop ${CONTAINER_NAME} 2>/dev/null || true
    $DOCKER rm ${CONTAINER_NAME} 2>/dev/null || true
fi

# Crear directorio de cache si no existe
mkdir -p ~/.cache/huggingface

echo -e "${YELLOW}Iniciando vLLM con ${MODEL}...${NC}"
echo "Esto puede tardar varios minutos la primera vez (descarga del modelo ~18GB FP8)"
echo ""

# Lanzar contenedor con imagen NVIDIA NGC
# GB10: 1 GPU, 128GB unificada, Blackwell arch, FP8 nativo
$DOCKER run -d \
    --name ${CONTAINER_NAME} \
    --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p ${PORT}:8000 \
    --ipc=host \
    ${VLLM_IMAGE} \
    vllm serve ${MODEL} \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 32768 \
    --dtype auto \
    --trust-remote-code \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3

echo -e "${GREEN}[OK]${NC} Contenedor iniciado"
echo ""
echo "Esperando a que el servidor esté listo..."
echo "(Puedes ver los logs con: $DOCKER logs -f ${CONTAINER_NAME})"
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
    if ! $DOCKER ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo -e "${RED}Error: El contenedor se detuvo inesperadamente${NC}"
        echo "Logs:"
        $DOCKER logs ${CONTAINER_NAME} --tail 50
        exit 1
    fi

    echo "  Esperando... (${WAIT_TIME}s / ${MAX_WAIT}s)"
    sleep $INTERVAL
    WAIT_TIME=$((WAIT_TIME + INTERVAL))
done

if [ $WAIT_TIME -ge $MAX_WAIT ]; then
    echo -e "${RED}Error: Timeout esperando al servidor${NC}"
    $DOCKER logs ${CONTAINER_NAME} --tail 50
    exit 1
fi

echo ""
echo -e "${YELLOW}=== Probando API formato OpenAI ===${NC}"
echo ""

# Test con formato OpenAI
RESPONSE=$(curl -s http://localhost:${PORT}/v1/chat/completions \
    -H "Content-Type: application/json" \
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
echo "  - OpenAI:    http://localhost:${PORT}/v1/chat/completions"
echo "  - Health:    http://localhost:${PORT}/health"
echo ""
echo "Comandos útiles:"
echo "  - Ver logs:      $DOCKER logs -f ${CONTAINER_NAME}"
echo "  - Detener:       $DOCKER stop ${CONTAINER_NAME}"
echo "  - Reiniciar:     $DOCKER restart ${CONTAINER_NAME}"
echo ""
