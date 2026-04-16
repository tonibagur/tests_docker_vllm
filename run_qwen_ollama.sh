#!/bin/bash

# Script para lanzar Qwen3.5-27B con Ollama (GGUF cuantizado)
# Configurado para 2x RTX 3090 (48GB VRAM total)
# Ollama soporta API Anthropic nativamente en /v1/messages

set -e

MODEL="qwen3.5:27b"
CONTAINER_NAME="ollama-qwen"
PORT=11434

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}=== Ollama Qwen3.5-27B Launcher ===${NC}"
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
mkdir -p ~/.ollama

echo -e "${YELLOW}Iniciando Ollama...${NC}"

# Lanzar contenedor Ollama
docker run -d \
    --name ${CONTAINER_NAME} \
    --gpus all \
    -v ~/.ollama:/root/.ollama \
    -p ${PORT}:11434 \
    ollama/ollama

echo -e "${GREEN}[OK]${NC} Contenedor iniciado"
echo ""
echo "Esperando a que Ollama esté listo..."

# Esperar a que Ollama esté listo
MAX_WAIT=60
WAIT_TIME=0
INTERVAL=3

while [ $WAIT_TIME -lt $MAX_WAIT ]; do
    if curl -s http://localhost:${PORT}/api/tags > /dev/null 2>&1; then
        echo -e "${GREEN}[OK]${NC} Ollama listo!"
        break
    fi

    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo -e "${RED}Error: El contenedor se detuvo inesperadamente${NC}"
        docker logs ${CONTAINER_NAME} --tail 50
        exit 1
    fi

    echo "  Esperando... (${WAIT_TIME}s / ${MAX_WAIT}s)"
    sleep $INTERVAL
    WAIT_TIME=$((WAIT_TIME + INTERVAL))
done

if [ $WAIT_TIME -ge $MAX_WAIT ]; then
    echo -e "${RED}Error: Timeout esperando a Ollama${NC}"
    docker logs ${CONTAINER_NAME} --tail 50
    exit 1
fi

echo ""
echo -e "${YELLOW}Descargando modelo ${MODEL} (~17GB)...${NC}"
echo "Esto puede tardar varios minutos la primera vez"
echo ""

# Descargar modelo
docker exec ${CONTAINER_NAME} ollama pull ${MODEL}

echo ""
echo -e "${GREEN}[OK]${NC} Modelo descargado"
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
echo "  - Ollama:    http://localhost:${PORT}/api/generate"
echo "  - Health:    http://localhost:${PORT}/api/tags"
echo ""
echo "Comandos útiles:"
echo "  - Ver logs:      docker logs -f ${CONTAINER_NAME}"
echo "  - Detener:       docker stop ${CONTAINER_NAME}"
echo "  - Reiniciar:     docker restart ${CONTAINER_NAME}"
echo "  - Chat directo:  docker exec -it ${CONTAINER_NAME} ollama run ${MODEL}"
echo ""
