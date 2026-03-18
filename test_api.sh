#!/bin/bash

# Script para probar la API de vLLM con diferentes formatos

PORT=8000
MODEL="Qwen/Qwen3.5-27B-GPTQ-Int4"

echo "=== Test API Anthropic (/v1/messages) ==="
echo ""

curl -s http://localhost:${PORT}/v1/messages \
    -H "Content-Type: application/json" \
    -H "x-api-key: dummy" \
    -d '{
        "model": "'"${MODEL}"'",
        "max_tokens": 512,
        "messages": [
            {"role": "user", "content": "'"${1:-Explica qué es Docker en 2 frases.}"'"}
        ]
    }' | python3 -m json.tool 2>/dev/null || cat

echo ""
echo ""
echo "=== Test API OpenAI (/v1/chat/completions) ==="
echo ""

curl -s http://localhost:${PORT}/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "'"${MODEL}"'",
        "max_tokens": 512,
        "messages": [
            {"role": "user", "content": "'"${1:-Explica qué es Docker en 2 frases.}"'"}
        ]
    }' | python3 -m json.tool 2>/dev/null || cat

echo ""
