#!/bin/bash
# Every match must come out bit-identical natively and in the browser build. The cases are
# independent, so they run side by side (JOBS at a time).
cd "$(dirname "$0")/.." || exit 1
one() {
  local name=$1 native=$2 wasm=$3 a b
  a=$(sim/target/release/$native | sed 's/.*hash=//')
  b=$(node tools/hash.mjs $wasm | sed 's/.*hash=//')
  if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "$name  native=$a wasm=$b  OK"; else echo "$name  native=$a wasm=$b  MISMATCH"; return 1; fi
}
export -f one
{
  for r in 0 1 2; do for s in 1 42 1337 99999; do
    echo "rev $r seed $s|bench --hash $s --cars 12 --rev $r|$s 12 0 $r"
  done; done
  for s in 1 42 1337; do
    echo "player seed $s|bench --hash $s --cars 12 --player|$s 12 1"
    echo "attn seed $s|bench --hash $s --cars 12 --attn|$s 12 0 2 attn"
    echo "heist seed $s|heist hash $s|$s 3x3 0 2 heist"
    echo "heist-evolved seed $s|heist hash $s --evolved|$s 3x3 0 2 heist-evolved"
  done
  for m in 0 1 2 3 4; do for c in 3 4; do
    echo "heist map $m crews $c|heist hash 7 --crews $c --map $m --evolved|7 ${c}x3 0 2 heist-evolved $m"
    echo "bodies map $m crews $c|heist hash 1$m --crews $c --map $m --evolved --bodies|1$m ${c}x3 0 2 heist-bodies $m"
  done; done
} > /tmp/bump-cases.$$
tr '|' '\n' < /tmp/bump-cases.$$ | tr '\n' '\0' | xargs -0 -n 3 -P "${JOBS:-6}" bash -c 'one "$@"' _
code=$?
rm -f /tmp/bump-cases.$$
exit $code
