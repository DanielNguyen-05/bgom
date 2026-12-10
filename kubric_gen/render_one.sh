#!/usr/bin/env bash
# Render one clip inside the Kubric container.   bash kubric_gen/render_one.sh <out_root> <seed> <variant> [tau]
# RUNTIME=apptainer (default, cluster; image $SIF) | docker (image $IMAGE). Skips clips already rendered.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$1; SEED=$2; VARIANT=$3; TAU=${4:-}
DIR="$ROOT/$(printf 's%07d' "$SEED")_$VARIANT"
[ -f "$DIR/events.json" ] && { echo "exists $DIR"; exit 0; }
mkdir -p "$ROOT"
extra=(); [ -n "$TAU" ] && extra=(--tau "$TAU")
REAL=$(readlink -f "$ROOT")          # data/ may be a symlink to /media02: bind its real location too
t0=$(date +%s)
case ${RUNTIME:-apptainer} in
  apptainer)
    if command -v apptainer >/dev/null; then C=apptainer; else C=singularity; fi
    $C exec --cleanenv --bind "$PWD:/work" --bind "$REAL:$REAL" --pwd /work "${SIF:-containers/kubruntu.sif}" \
      python3 kubric_gen/generate_occlusion_clip.py --seed "$SEED" --variant "$VARIANT" "${extra[@]}" --out "$REAL/$(basename "$DIR")" ;;
  docker)
    docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -v "$REAL:$REAL" -w /work "${IMAGE:-kubricdockerhub/kubruntu}" \
      python3 kubric_gen/generate_occlusion_clip.py --seed "$SEED" --variant "$VARIANT" "${extra[@]}" --out "$REAL/$(basename "$DIR")" ;;
  *) echo "unknown RUNTIME"; exit 1 ;;
esac
echo "rendered $DIR in $(( $(date +%s) - t0 ))s"
