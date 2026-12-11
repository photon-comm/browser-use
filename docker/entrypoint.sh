#!/bin/sh
# Gives the non-root app user ownership of Railway's mounted data volume, then drops privileges.
set -eu

DATA_DIR="${DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"

if [ "$(id -u)" -eq 0 ]; then
  chown -R app:app "$DATA_DIR"
  export HOME=/home/app
  exec setpriv --reuid=1000 --regid=1000 --clear-groups -- "$@"
fi

exec "$@"
