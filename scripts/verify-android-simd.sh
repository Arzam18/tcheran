#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <neon-binary> <dotprod-binary> <llvm-objdump>" >&2
  exit 2
fi

NEON_BIN="$1"
DOTPROD_BIN="$2"
OBJDUMP="$3"
READELF="$(dirname "$OBJDUMP")/llvm-readelf"

for path in "$NEON_BIN" "$DOTPROD_BIN" "$OBJDUMP" "$READELF"; do
  [[ -x "$path" || -f "$path" ]] || {
    echo "Missing required file: $path" >&2
    exit 1
  }
done

verify_elf() {
  local binary="$1"
  local label="$2"
  local header="${RUNNER_TEMP:-/tmp}/${label}-elf-header.txt"
  local program_headers="${RUNNER_TEMP:-/tmp}/${label}-program-headers.txt"
  local dynamic="${RUNNER_TEMP:-/tmp}/${label}-dynamic.txt"

  "$READELF" -h "$binary" > "$header"
  grep -q 'AArch64' "$header" || {
    echo "$label is not an AArch64 ELF" >&2
    exit 1
  }
  grep -q 'DYN' "$header" || {
    echo "$label is not a PIE/DYN executable" >&2
    exit 1
  }

  "$READELF" -lW "$binary" > "$program_headers"
  grep -q '/system/bin/linker64' "$program_headers" || {
    echo "$label does not use Android linker64" >&2
    exit 1
  }

  local load_count=0
  while read -r alignment; do
    [[ -n "$alignment" ]] || continue
    load_count=$((load_count + 1))
    local value=$((alignment))
    if (( value < 16384 )); then
      echo "$label has a PT_LOAD alignment below 16 KiB: $alignment" >&2
      exit 1
    fi
  done < <(awk '$1 == "LOAD" { print $NF }' "$program_headers")

  (( load_count > 0 )) || {
    echo "$label has no PT_LOAD segments" >&2
    exit 1
  }

  "$READELF" -dW "$binary" > "$dynamic"
  if grep -Fq 'libc++_shared.so' "$dynamic"; then
    echo "$label unexpectedly depends on libc++_shared.so" >&2
    exit 1
  fi
}

NEON_DIS="${RUNNER_TEMP:-/tmp}/tcheran-neon-disassembly.txt"
DOTPROD_DIS="${RUNNER_TEMP:-/tmp}/tcheran-dotprod-disassembly.txt"

verify_elf "$NEON_BIN" "tcheran-neon"
verify_elf "$DOTPROD_BIN" "tcheran-dotprod"

"$OBJDUMP" -d "$NEON_BIN" > "$NEON_DIS"
"$OBJDUMP" -d "$DOTPROD_BIN" > "$DOTPROD_DIS"

if ! grep -Eiq '\b(sqdmulh|smull|smlal|add|sub)[[:space:]]+v[0-9]+' "$NEON_DIS"; then
  echo "Baseline binary has no recognized NEON vector arithmetic" >&2
  exit 1
fi

if grep -Eiq '\b(sdot|udot)[[:space:]]+v[0-9]+' "$NEON_DIS"; then
  echo "Baseline NEON binary unexpectedly contains DotProd instructions" >&2
  exit 1
fi

if ! grep -Eiq '\bsdot[[:space:]]+v[0-9]+' "$DOTPROD_DIS"; then
  echo "DotProd binary does not contain the expected SDOT instruction" >&2
  exit 1
fi

echo "Verified: AArch64 PIE, Android linker64, 16 KiB PT_LOAD alignment, no libc++_shared.so."
echo "Verified: baseline NEON contains vector arithmetic but no DotProd; DotProd build contains SDOT."
