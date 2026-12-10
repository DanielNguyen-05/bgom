#!/usr/bin/env bash
# LOGIN NODE, once: keep big files off the /media quota (~100 GB; a full quota corrupts checkpoints).
# data/ runs/ results/ containers/ .cache/ become symlinks into $STORAGE (/media02, 5 TB).
#   bash slurm/setup_storage.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/cluster.env
mkdir -p "$STORAGE"
for d in data runs results containers .cache; do
  mkdir -p "$STORAGE/$d"
  if [ -L "$d" ]; then
    echo "ok      $d -> $(readlink "$d")"
  elif [ -e "$d" ]; then
    if [ -z "$(ls -A "$d")" ]; then rmdir "$d"; ln -s "$STORAGE/$d" "$d"; echo "linked  $d -> $STORAGE/$d"
    else echo "SKIP    $d exists and is not empty: move its content to $STORAGE/$d, delete it, rerun"; fi
  else
    ln -s "$STORAGE/$d" "$d"; echo "linked  $d -> $STORAGE/$d"
  fi
done
du -sh "$STORAGE" 2>/dev/null || true
df -h /media /media02 2>/dev/null || true
