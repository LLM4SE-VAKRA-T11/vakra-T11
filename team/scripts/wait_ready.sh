#!/usr/bin/env bash
# Wait until the tool server inside the container answers.
for _ in $(seq 1 60); do
  if docker exec capability_3_multihop_reasoning curl -sf http://localhost:8000/openapi.json >/dev/null 2>&1; then
    echo "Tool server is ready."
    exit 0
  fi
  sleep 1
done
echo "Not ready after 60 s. Look at: docker compose logs"
exit 1
