#!/bin/bash
# Run "$@" in a private mount namespace where shared and other users' trees are read-only.
# Nothing is written to them: the check uses access(2) (test -w), which reports EROFS.
# Extra read-only paths can be added with ESP_LAB_RO_PATHS (space separated).
exec unshare -Urm bash -c '
for p in /global/cfs/cdirs/e3sm /global/cfs/cdirs/m5451 /pscratch/sd/m/mahf708 /pscratch/sd/z $ESP_LAB_RO_PATHS; do
  [ -d "$p" ] || continue
  mount --rbind "$p" "$p" && mount -o remount,ro,bind "$p" || { echo "read-only mount of $p failed" >&2; exit 97; }
  if [ -w "$p" ]; then echo "$p is still writable" >&2; exit 98; fi
done
exec "$@"' _ "$@"
