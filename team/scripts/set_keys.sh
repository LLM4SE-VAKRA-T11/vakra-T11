#!/usr/bin/env bash
# Asks for API keys and saves them in .env. What you paste stays hidden.
#   bash scripts/set_keys.sh                    all keys
#   bash scripts/set_keys.sh CEREBRAS_API_KEY   just this one
# Press Enter without typing to leave a key as it is. Other keys in .env are kept.
set -euo pipefail
file="${ENV_FILE:-$(cd "$(dirname "$0")/.." && pwd)/.env}"
umask 077
touch "$file"
if [ $# -eq 0 ]; then set -- CEREBRAS_API_KEY DEEPINFRA_API_KEY GROQ_API_KEY; fi
for name in "$@"; do
  read -r -s -p "Paste $name and press Enter: " new || true
  echo
  new="$(printf '%s' "$new" | tr -d '[:space:]')"
  if [ -n "$new" ]; then
    others="$(grep -v "^$name=" "$file" || true)"
    printf '%s\n%s=%s\n' "$others" "$name" "$new" > "$file"
  fi
done
echo "Saved in $file"
awk -F= '/^[A-Z_]+=/ {print "  " $1 ": " (length($2) ? "set" : "EMPTY")}' "$file"
