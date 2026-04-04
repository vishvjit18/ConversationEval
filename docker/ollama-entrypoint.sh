#!/bin/sh
# Start Ollama server in background, pull model, then keep running
ollama serve &
sleep 5
ollama pull "${MODEL_NAME:-llama3.2:3b-instruct-q4_K_M}"
wait
