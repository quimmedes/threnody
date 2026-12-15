#!/usr/bin/env bash
# Idempotently (re)start the Vite dev server on :5173 (detached). Safe to call from any agent.
cd "$(dirname "$0")/.."
if curl -s -o /dev/null -m 2 http://localhost:5173/ ; then echo "devserver already running on :5173"; exit 0; fi
nohup npx vite --port 5173 --strictPort --host 127.0.0.1 > /tmp/vite-dev.log 2>&1 &
for i in $(seq 1 40); do sleep 0.5; if curl -s -o /dev/null -m 2 http://localhost:5173/ ; then echo "devserver started on :5173"; exit 0; fi; done
echo "devserver failed to start; see /tmp/vite-dev.log"; tail -20 /tmp/vite-dev.log; exit 1
