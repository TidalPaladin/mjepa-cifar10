set -e
dest=${0:A:h}
source "$dest/tvpaths.sh"
export CUDA_VISIBLE_DEVICES=2
for key in "$@";do
 d=${(P)key}
 .venv/bin/python "$dest/time_model.py" "$key" "$d" /mnt/data/cifar10 >"$dest/$key-time.jsonl" 2>"$dest/$key-time.log"
 tail -1 "$dest/$key-time.jsonl"
done
