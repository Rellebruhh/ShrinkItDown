#!/usr/bin/env bash
# Run the ShrinkItDown development hardware pilot on a connected Arduino UNO Q over ADB.
# Uses tools/pilot.py unchanged on-device, stages one GGUF model at a time, pulls all
# outputs (including failures) into runs/uno-*, and removes only verified staged models.
set -euo pipefail

SCRIPT_PATH=$(readlink -f "$0")
cd "$(dirname "$SCRIPT_PATH")/.."
REPO_ROOT=$(pwd -P)

ADB_BIN="${ADB:-$HOME/Android/Sdk/platform-tools/adb}"
ADB_SERIAL="${ADB_SERIAL:-}"
EXPECTED_MODEL="Arduino UnoQ"
PINNED_ARM64_TAR_SHA="9529997e39e36e0be8deb77e5bcb1c932148e1c433cbb5008878c7ed8258e5c8"
PROTECTED_RUNTIME_DIR="/home/arduino/shrinkitdown/runtime-b13729"
DEFAULT_BOARD_SERVER="${PROTECTED_RUNTIME_DIR}/llama-server"
KNOWN_MODEL_RE='^(f16|q4cal|q4|q8)\.gguf(\.partial)?$'

FORMATS=(f16 q4cal q4 q8)
CASES_PATH="evaluation/data/dev.jsonl"
SAMPLE=dev
FIRST_CASES=0
THREADS=2
REPEATS=1
TIMEOUT=90
MIN_FREE_MIB=256
RECONNECT_WAIT=15
REMOTE_DIR="/home/arduino/shrinkitdown/board-pilot"
REINSTALL_RUNTIME=0
RECOVER_ONLY=0
RECOVER_ID=""
NO_CLEANUP=0
SUFFIX=""

TMP_PATHS=()
cleanup_tmp() {
    local p
    for p in "${TMP_PATHS[@]+"${TMP_PATHS[@]}"}"; do
        if [[ -n "$p" && -e "$p" ]]; then
            rm -rf -- "$p"
        fi
    done
}
trap cleanup_tmp EXIT

die() {
    echo "ERROR: $*" >&2
    exit 1
}

log() {
    printf '[board %s] %s\n' "$(date -u +%H:%M:%S)" "$*"
}

need_arg() {
    [[ $# -ge 2 ]] || die "Option $1 requires an argument"
}

now_ms() {
    python3 -c 'import time; print(int(time.time() * 1000))'
}

sha256_file() {
    sha256sum -- "$1" | awk '{print $1}'
}

validate_token() {
    local label=$1 val=$2
    [[ -n "$val" && "$val" != "." && "$val" != ".." && "$val" =~ ^[A-Za-z0-9._-]+$ ]] || \
        die "Invalid $label: '$val'"
}

validate_nonneg_int() {
    local label=$1 val=$2
    [[ "$val" =~ ^(0|[1-9][0-9]*)$ ]] || die "$label must be a non-negative integer (got: '$val')"
}

validate_positive_int() {
    local label=$1 val=$2
    [[ "$val" =~ ^[1-9][0-9]*$ ]] || die "$label must be a positive integer (got: '$val')"
}

validate_format() {
    local fmt=$1
    case "$fmt" in
        f16|q8|q4|q4cal) return 0 ;;
        *) die "Unsupported format '$fmt' (allowed: f16 q8 q4 q4cal)" ;;
    esac
}

validate_remote_dir() {
    local dir=$1
    [[ "$dir" == /home/arduino/shrinkitdown/* ]] || \
        die "--remote-dir must reside under /home/arduino/shrinkitdown/ (got: '$dir')"
    [[ "$dir" != "$PROTECTED_RUNTIME_DIR" && "$dir" != "$PROTECTED_RUNTIME_DIR"/* ]] || \
        die "--remote-dir must not target or live under $PROTECTED_RUNTIME_DIR"
    local rel="${dir#/home/arduino/shrinkitdown/}"
    local seg
    IFS='/' read -r -a _segs <<<"$rel"
    [[ ${#_segs[@]} -ge 1 ]] || die "Invalid --remote-dir: '$dir'"
    for seg in "${_segs[@]}"; do
        validate_token "--remote-dir segment" "$seg"
    done
}

usage() {
    cat <<'EOF'
Usage: tools/board.sh [options]

Options:
  --formats "f16 q4cal q4 q8"  Space- or comma-separated formats under .local/models/
  --sample dev|test            Defaults to dev. Use test only for a frozen, fresh file.
  --cases PATH                 Host cases JSONL (default: evaluation/data/dev.jsonl)
  --first-cases N              Use fixed first N DEV cases across all variants (e.g. 4)
  --smoke                      Alias for --first-cases 4 (hardware smoke fallback)
  --threads N                  Board CPU threads for llama-server (default: 2)
  --repeats N                  Trials per case (default: 1)
  --timeout SEC                Per-request timeout in seconds (default: 90)
  --min-free-mib MIB           Required free disk headroom above model size (default: 256)
  --reconnect-wait SEC         Seconds to wait for ADB reconnect before pull (default: 15)
  --remote-dir PATH            Board directory under /home/arduino/shrinkitdown/
                               (default: /home/arduino/shrinkitdown/board-pilot)
  --reinstall-runtime          Extract verified .local/cache/arm64.tar.gz into REMOTE_DIR
  --recover                    Pull uncollected uno-* board runs, verify SHA-256, and clean
                               only known staged models if all pulls succeed and verify
  --recover-id ID              Implies --recover; pull only matching run ID or suffix
                               (e.g. dev20261227T0907Z); never deletes staged models
  --no-cleanup                 Keep staged models on board even after verified pulls
  --suffix TOKEN               Unique suffix for runs/uno-<format>-<suffix>
  -h, --help                   Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --formats)
            need_arg "$@"
            FORMATS=()
            IFS=', ' read -r -a _raw_formats <<<"$2"
            for _f in "${_raw_formats[@]+"${_raw_formats[@]}"}"; do
                [[ -n "$_f" ]] && FORMATS+=("$_f")
            done
            shift 2
            ;;
        --sample)
            need_arg "$@"
            SAMPLE="$2"
            shift 2
            ;;
        --cases)
            need_arg "$@"
            CASES_PATH="$2"
            shift 2
            ;;
        --first-cases)
            need_arg "$@"
            FIRST_CASES="$2"
            shift 2
            ;;
        --smoke)
            FIRST_CASES=4
            shift
            ;;
        --threads)
            need_arg "$@"
            THREADS="$2"
            shift 2
            ;;
        --repeats)
            need_arg "$@"
            REPEATS="$2"
            shift 2
            ;;
        --timeout)
            need_arg "$@"
            TIMEOUT="$2"
            shift 2
            ;;
        --min-free-mib)
            need_arg "$@"
            MIN_FREE_MIB="$2"
            shift 2
            ;;
        --reconnect-wait)
            need_arg "$@"
            RECONNECT_WAIT="$2"
            shift 2
            ;;
        --remote-dir)
            need_arg "$@"
            REMOTE_DIR="${2%/}"
            shift 2
            ;;
        --reinstall-runtime)
            REINSTALL_RUNTIME=1
            shift
            ;;
        --recover)
            RECOVER_ONLY=1
            shift
            ;;
        --recover-id)
            need_arg "$@"
            RECOVER_ONLY=1
            RECOVER_ID="$2"
            shift 2
            ;;
        --no-cleanup)
            NO_CLEANUP=1
            shift
            ;;
        --suffix)
            need_arg "$@"
            SUFFIX="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$SAMPLE" in
    dev) ;;
    test)
        [[ "$FIRST_CASES" == 0 ]] || die "Cannot restrict a test to smoke cases"
        [[ "$(sha256_file "$CASES_PATH")" != "$(sha256_file evaluation/data/dev.jsonl)" ]] || \
            die "Development cases cannot be designated a final test"
        ;;
    *) die "--sample must be dev or test" ;;
esac
validate_remote_dir "$REMOTE_DIR"
[[ ${#FORMATS[@]} -gt 0 ]] || die "No model formats specified"
for _fmt in "${FORMATS[@]}"; do
    validate_format "$_fmt"
done
validate_positive_int "--threads" "$THREADS"
validate_positive_int "--repeats" "$REPEATS"
validate_positive_int "--timeout" "$TIMEOUT"
validate_positive_int "--min-free-mib" "$MIN_FREE_MIB"
validate_nonneg_int "--first-cases" "$FIRST_CASES"
validate_nonneg_int "--reconnect-wait" "$RECONNECT_WAIT"
[[ -z "$RECOVER_ID" ]] || validate_token "--recover-id" "$RECOVER_ID"
[[ -z "$SUFFIX" ]] || validate_token "--suffix" "$SUFFIX"
if [[ -n "$ADB_SERIAL" ]]; then
    [[ "$ADB_SERIAL" =~ ^[A-Za-z0-9.:_-]+$ ]] || die "Invalid ADB_SERIAL: '$ADB_SERIAL'"
fi

for cmd in python3 sha256sum readlink awk tr mktemp cp mv rm timeout; do
    command -v "$cmd" >/dev/null 2>&1 || die "Required host command missing: $cmd"
done
[[ -x "$ADB_BIN" ]] || die "ADB binary unavailable or not executable at: $ADB_BIN"

adb_cmd() {
    if [[ -n "$ADB_SERIAL" ]]; then
        "$ADB_BIN" -s "$ADB_SERIAL" "$@"
    else
        "$ADB_BIN" "$@"
    fi
}

board_free_bytes() {
    local out
    out=$(adb_cmd shell "df -PB1 /home/arduino | awk 'NR==2 {print \$4}'" | tr -d '\r\n')
    [[ "$out" =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$out"
}

board_sha256() {
    local remote_path=$1 out
    out=$(adb_cmd shell "sha256sum -- '$remote_path' | awk '{print \$1}'" | tr -d '\r\n')
    [[ "$out" =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s\n' "$out"
}

remote_list_dirs() {
    local remote_parent=$1
    adb_cmd shell "for d in '$remote_parent'/*; do [ -d \"\$d\" ] && [ ! -L \"\$d\" ] || continue; basename -- \"\$d\"; done" | tr -d '\r'
}

remote_list_models() {
    local remote_models=$1
    adb_cmd shell "for f in '$remote_models'/*; do [ -f \"\$f\" ] && [ ! -L \"\$f\" ] || continue; basename -- \"\$f\"; done" | tr -d '\r'
}

remote_file_digests() {
    local remote_dir=$1
    adb_cmd shell "for f in '$remote_dir'/*; do [ -f \"\$f\" ] && [ ! -L \"\$f\" ] || continue; sha256sum -- \"\$f\"; done" | tr -d '\r'
}

remote_paths_absent() {
    local check_expr="" p out
    (( $# > 0 )) || return 1
    for p in "$@"; do
        check_expr="${check_expr}[ ! -e '$p' ] && [ ! -L '$p' ] && "
    done
    out=$(adb_cmd shell "if ${check_expr}true; then echo ABSENT; else echo PRESENT; fi" | tr -d '\r\n') || return 1
    [[ "$out" == "ABSENT" ]]
}

check_no_orphan_processes() {
    local out
    # Walk /proc and ignore our own ancestor chain so the inspection command never self-matches.
    # Fail closed if /proc cannot be inspected, ADB fails, or any pilot.py / llama-server process matches.
    out=$(adb_cmd shell 'python3 -c '\''
import os, sys
if not os.path.isdir("/proc"):
    print("ERROR:no-proc")
    sys.exit(2)
ancestors = set()
pid = os.getpid()
while pid > 1 and pid not in ancestors:
    ancestors.add(pid)
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
            ppid = 0
            for line in f:
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
                    break
        pid = ppid
    except OSError:
        break
hits = []
for name in sorted(os.listdir("/proc")):
    if not name.isdigit():
        continue
    p = int(name)
    if p in ancestors:
        continue
    try:
        with open(f"/proc/{p}/comm", "r", encoding="utf-8", errors="ignore") as f:
            comm = f.read().strip()
        with open(f"/proc/{p}/cmdline", "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        continue
    except OSError as exc:
        print(f"ERROR:proc-read:{p}:{exc.errno}")
        sys.exit(2)
    args = [a.decode("utf-8", "ignore") for a in raw.split(b"\x00") if a]
    if not args and not comm:
        continue
    joined = " ".join([comm] + args)
    if "pilot.py" in joined or "llama-server" in joined:
        hits.append(f"{p}:{comm}")
if hits:
    print("BUSY:" + ",".join(hits[:10]))
else:
    print("CLEAR")
'\''' | tr -d '\r\n') || return 1
    if [[ "$out" == "CLEAR" ]]; then
        return 0
    fi
    log "WARNING: Orphan/active process check did not clear ($out)"
    return 1
}

verify_pulled_dir() {
    local remote_dir=$1 local_dir=$2
    local manifest_out line digest path base local_sha entry lbase count=0
    local -A expected_files=()
    manifest_out=$(remote_file_digests "$remote_dir") || return 1
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        digest="${line%% *}"
        path="${line#*  }"
        if [[ ! "$digest" =~ ^[0-9a-f]{64}$ || "$path" != "$remote_dir/"* ]]; then
            log "WARNING: Unexpected remote digest entry: $line"
            return 1
        fi
        base=$(basename -- "$path")
        if [[ -z "$base" || "$base" == "." || "$base" == ".." || ! "$base" =~ ^[A-Za-z0-9._-]+$ ]]; then
            log "WARNING: Unsafe remote filename rejected: '$base'"
            return 1
        fi
        if [[ -n "${expected_files[$base]+x}" ]]; then
            log "WARNING: Duplicate remote digest entry rejected: '$base'"
            return 1
        fi
        if [[ ! -f "$local_dir/$base" || -L "$local_dir/$base" ]]; then
            log "WARNING: Missing or non-regular pulled file: $local_dir/$base"
            return 1
        fi
        local_sha=$(sha256_file "$local_dir/$base")
        if [[ "$local_sha" != "$digest" ]]; then
            log "WARNING: SHA-256 mismatch for pulled '$base' ($local_sha != $digest)"
            return 1
        fi
        expected_files["$base"]=1
        count=$((count + 1))
    done <<<"$manifest_out"
    (( count > 0 )) || {
        log "WARNING: Remote run directory '$remote_dir' contained no verifiable regular files"
        return 1
    }
    local shopt_nullglob
    shopt_nullglob=$(shopt -p nullglob || true)
    shopt -s nullglob
    for entry in "$local_dir"/* "$local_dir"/.[!.]* "$local_dir"/..?*; do
        lbase=$(basename -- "$entry")
        if [[ -L "$entry" || ! -f "$entry" || -z "${expected_files[$lbase]+x}" ]]; then
            eval "$shopt_nullglob"
            log "WARNING: Unexpected or non-regular entry in pulled directory: '$lbase'"
            return 1
        fi
    done
    eval "$shopt_nullglob"
    return 0
}

LAST_QUARANTINE_DIR=""
quarantine_unverified_dir() {
    local src_dir=$1 rname=$2
    LAST_QUARANTINE_DIR=""
    [[ -d "$src_dir" ]] || return 0
    local shopt_nullglob
    local -a entries=()
    shopt_nullglob=$(shopt -p nullglob || true)
    shopt -s nullglob
    entries=("$src_dir"/* "$src_dir"/.[!.]* "$src_dir"/..?*)
    eval "$shopt_nullglob"
    (( ${#entries[@]} > 0 )) || return 0

    local qroot="$RUNS_REAL/quarantine"
    local stamp qdir n=1
    stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
    qdir="$qroot/${rname}-unverified-${stamp}"
    while [[ -e "$qdir" || -L "$qdir" ]]; do
        qdir="$qroot/${rname}-unverified-${stamp}-${n}"
        n=$((n + 1))
    done
    mkdir -p -- "$qroot"
    mv -- "$src_dir" "$qdir"
    LAST_QUARANTINE_DIR="$qdir"
    log "WARNING: Quarantined unverified pull for '$rname' at $qdir (canonical runs/$rname untouched)"
}

remove_known_staged_models() {
    local remote_models="$REMOTE_DIR/models"
    local listing fname removed=0
    local -a targets=()
    check_no_orphan_processes || {
        log "WARNING: Refusing staged model cleanup due to possible running pilot/llama-server or failed process check"
        return 1
    }
    listing=$(remote_list_models "$remote_models") || {
        log "WARNING: Could not list $remote_models; skipping staged model cleanup"
        return 1
    }
    while IFS= read -r fname; do
        [[ -n "$fname" ]] || continue
        if [[ "$fname" =~ $KNOWN_MODEL_RE ]]; then
            if adb_cmd shell "rm -f -- '$remote_models/$fname'" >/dev/null 2>&1; then
                targets+=("$remote_models/$fname")
                removed=$((removed + 1))
            else
                log "WARNING: Failed to remove staged model '$remote_models/$fname'"
                return 1
            fi
        else
            log "Leaving unrecognized file untouched: $remote_models/$fname"
        fi
    done <<<"$listing"
    if [[ ${#targets[@]} -gt 0 ]]; then
        if ! remote_paths_absent "${targets[@]}"; then
            log "WARNING: Could not positively confirm removal of staged model file(s) from $remote_models"
            return 1
        fi
        log "Removed and confirmed absent $removed verified staged model file(s) from $remote_models"
    fi
    return 0
}

update_recovered_board_json() {
    local bjson=$1 run_dir=$2 staged_removed=$3 free_after=$4
    [[ -f "$bjson" ]] || return 0
    BJSON_PATH="$bjson" RUN_DIR_PATH="$run_dir" STAGED_REMOVED="$staged_removed" FREE_AFTER_VAL="$free_after" \
        python3 - <<'PYEOF'
import datetime, json, os
from pathlib import Path

bjson = Path(os.environ["BJSON_PATH"])
run_dir = Path(os.environ["RUN_DIR_PATH"])
staged_removed = os.environ["STAGED_REMOVED"] == "true"
free_raw = os.environ["FREE_AFTER_VAL"]
data = json.loads(bjson.read_text())

files = sorted(p.name for p in run_dir.iterdir() if p.is_file() and p.name not in ("board.json", "console.log"))
manifest_present = (run_dir / "manifest.json").is_file()
data["pull_succeeded"] = True
data["pull_verified_sha256"] = True
data["manifest_present"] = manifest_present
data["recovered_files"] = files
data["utc_recovered"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
if staged_removed:
    data["staged_model_removed"] = True
if free_raw.isdigit():
    data["disk_free_after_cleanup_bytes"] = int(free_raw)
if data.get("state") in ("interrupted_adb_disconnect", "recovered_partial", "pull_unverified"):
    data["state"] = "recovered_after_disconnect" if manifest_present else "recovered_partial"
bjson.write_text(json.dumps(data, indent=2) + "\n")
PYEOF
}

record_recovery_conflict_board_json() {
    local bjson=$1
    shift
    [[ -f "$bjson" ]] || return 0
    local joined
    joined=$(IFS=,; printf '%s' "$*")
    BJSON_PATH="$bjson" CONFLICT_FILES="$joined" \
        python3 - <<'PYEOF'
import datetime, json, os
from pathlib import Path

bjson = Path(os.environ["BJSON_PATH"])
conflicts = [c for c in os.environ["CONFLICT_FILES"].split(",") if c]
data = json.loads(bjson.read_text())
# Preserve prior valid state and pull_verified_sha256; never mark conflicting contents verified.
data["last_recovery_conflict"] = True
data["conflict_files"] = conflicts
data["utc_last_recovery_attempt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
bjson.write_text(json.dumps(data, indent=2) + "\n")
PYEOF
}

LAST_CONFLICT_FILES=()
copy_verified_files() {
    local src_dir=$1 dst_dir=$2
    local entry base dst_file src_sha dst_sha rec_file stamp
    local conflict=0
    local shopt_nullglob
    LAST_CONFLICT_FILES=()
    mkdir -p -- "$dst_dir"
    shopt_nullglob=$(shopt -p nullglob || true)
    shopt -s nullglob
    for entry in "$src_dir"/*; do
        [[ -f "$entry" && ! -L "$entry" ]] || continue
        base=$(basename -- "$entry")
        if [[ -z "$base" || "$base" == "." || "$base" == ".." || ! "$base" =~ ^[A-Za-z0-9._-]+$ ]]; then
            log "WARNING: Skipping unsafe filename '$base'"
            LAST_CONFLICT_FILES+=("$base")
            conflict=1
            continue
        fi
        # Never overwrite host-side wrapper provenance or console stream
        if [[ "$base" == "board.json" || "$base" == "console.log" ]]; then
            continue
        fi
        dst_file="$dst_dir/$base"
        if [[ ! -e "$dst_file" && ! -L "$dst_file" ]]; then
            cp -p -- "$entry" "$dst_file"
        elif [[ ! -f "$dst_file" || -L "$dst_file" ]]; then
            src_sha=$(sha256_file "$entry")
            stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
            rec_file="$dst_dir/recovered-$base"
            if [[ -e "$rec_file" || -L "$rec_file" ]]; then
                if [[ -f "$rec_file" && ! -L "$rec_file" && "$(sha256_file "$rec_file")" == "$src_sha" ]]; then
                    log "WARNING: Local '$dst_file' is non-regular or symlink; existing matching '$rec_file' retained"
                else
                    rec_file="$dst_dir/recovered-${stamp}-$base"
                    log "WARNING: Local '$dst_file' is non-regular or symlink; saving remote copy as '$rec_file'"
                    cp -p -- "$entry" "$rec_file"
                fi
            else
                log "WARNING: Local '$dst_file' is non-regular or symlink; saving remote copy as '$rec_file'"
                cp -p -- "$entry" "$rec_file"
            fi
            LAST_CONFLICT_FILES+=("$base")
            conflict=1
        else
            src_sha=$(sha256_file "$entry")
            dst_sha=$(sha256_file "$dst_file")
            if [[ "$src_sha" != "$dst_sha" ]]; then
                stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
                rec_file="$dst_dir/recovered-$base"
                if [[ -e "$rec_file" || -L "$rec_file" ]]; then
                    if [[ -f "$rec_file" && ! -L "$rec_file" && "$(sha256_file "$rec_file")" == "$src_sha" ]]; then
                        log "WARNING: Local '$dst_file' differs from remote; existing matching '$rec_file' retained"
                    else
                        rec_file="$dst_dir/recovered-${stamp}-$base"
                        log "WARNING: Local '$dst_file' differs from remote; preserving existing canonical file and saving remote copy as '$rec_file'"
                        cp -p -- "$entry" "$rec_file"
                    fi
                else
                    log "WARNING: Local '$dst_file' differs from remote; preserving existing canonical file and saving remote copy as '$rec_file'"
                    cp -p -- "$entry" "$rec_file"
                fi
                LAST_CONFLICT_FILES+=("$base")
                conflict=1
            fi
        fi
    done
    eval "$shopt_nullglob"
    if [[ "$conflict" -eq 1 ]]; then
        return 2
    fi
    return 0
}

# Verify ADB connectivity and single target device
if [[ -z "$ADB_SERIAL" ]]; then
    mapfile -t ATTACHED < <("$ADB_BIN" devices | awk 'NR>1 && $2=="device" {print $1}')
    [[ ${#ATTACHED[@]} -gt 0 ]] || die "No online ADB device found via $ADB_BIN"
    [[ ${#ATTACHED[@]} -eq 1 ]] || die "Multiple ADB devices attached (${ATTACHED[*]}); set ADB_SERIAL"
    ADB_SERIAL="${ATTACHED[0]}"
fi
[[ "$(adb_cmd get-state 2>/dev/null || true)" == "device" ]] || \
    die "ADB target $ADB_SERIAL is not in 'device' state"

# Verify board identity and environment (read-only checks, no sudo)
DEVICE_MODEL=$(adb_cmd shell 'tr -d "\0\r\n" </proc/device-tree/model' | tr -d '\r')
[[ "$DEVICE_MODEL" == "$EXPECTED_MODEL" ]] || \
    die "Unexpected board identity: '$DEVICE_MODEL' (expected '$EXPECTED_MODEL')"

BOARD_ARCH=$(adb_cmd shell 'uname -m' | tr -d '\r\n')
[[ "$BOARD_ARCH" == "aarch64" ]] || die "Unexpected board architecture: '$BOARD_ARCH' (expected aarch64)"

BOARD_KERNEL=$(adb_cmd shell 'uname -r' | tr -d '\r\n')
BOARD_PYTHON=$(adb_cmd shell 'python3 --version' | tr -d '\r\n')
[[ -n "$BOARD_PYTHON" ]] || die "python3 unavailable on board"

log "Connected to '$DEVICE_MODEL' (arch=$BOARD_ARCH, kernel=$BOARD_KERNEL, $BOARD_PYTHON)"

mkdir -p -- "$REPO_ROOT/runs"
RUNS_REAL=$(readlink -f "$REPO_ROOT/runs")

recover_runs() {
    local remote_runs_dir="$REMOTE_DIR/runs"
    local remote_runs all_ok=1 matched=0 rname dst tmp_parent pulled_dir copy_rc
    local -a verified_runs=()

    check_no_orphan_processes || \
        die "Possible running pilot/llama-server detected or process check failed on board; refusing recovery"

    adb_cmd shell "mkdir -p -- '$remote_runs_dir' '$REMOTE_DIR/models'"
    remote_runs=$(remote_list_dirs "$remote_runs_dir") || \
        die "Failed to list remote runs under $remote_runs_dir"

    if [[ -n "$remote_runs" ]]; then
        while IFS= read -r rname; do
            [[ -n "$rname" ]] || continue
            if [[ ! "$rname" =~ ^uno-[A-Za-z0-9._-]+$ || "$rname" == *".."* ]]; then
                log "Skipping non-project or invalid remote directory: '$rname'"
                continue
            fi
            if [[ -n "$RECOVER_ID" && "$rname" != "$RECOVER_ID" && "$rname" != uno-*-"$RECOVER_ID" ]]; then
                continue
            fi
            matched=$((matched + 1))
            dst="$RUNS_REAL/$rname"
            tmp_parent=$(mktemp -d "$RUNS_REAL/.pull-XXXXXX")
            TMP_PATHS+=("$tmp_parent")
            pulled_dir="$tmp_parent/$rname"

            log "Pulling remote run '$rname' into runs/$rname"
            if adb_cmd pull "$remote_runs_dir/$rname" "$tmp_parent" >/dev/null && \
               [[ -d "$pulled_dir" ]] && \
               verify_pulled_dir "$remote_runs_dir/$rname" "$pulled_dir"; then
                if copy_verified_files "$pulled_dir" "$dst"; then
                    verified_runs+=("$rname")
                    log "Verified pull for runs/$rname"
                else
                    copy_rc=$?
                    if [[ "$copy_rc" -eq 2 ]]; then
                        log "WARNING: Conflict between verified remote pull and existing canonical runs/$rname; preserving prior evidence and refusing to mark verified"
                        record_recovery_conflict_board_json "$dst/board.json" "${LAST_CONFLICT_FILES[@]+"${LAST_CONFLICT_FILES[@]}"}"
                    else
                        log "WARNING: Failed to copy verified files for '$rname'"
                    fi
                    all_ok=0
                fi
            else
                quarantine_unverified_dir "$pulled_dir" "$rname"
                log "WARNING: Pull or SHA-256 verification failed for '$rname'; keeping staged models untouched"
                all_ok=0
            fi
            rm -rf -- "$tmp_parent"
        done <<<"$remote_runs"
    fi

    if [[ -n "$RECOVER_ID" && "$matched" -eq 0 ]]; then
        log "No remote run matching '$RECOVER_ID' found under $remote_runs_dir"
    fi

    local cleanup_done="false"
    if [[ "$NO_CLEANUP" -eq 1 ]]; then
        log "Skipping staged model cleanup (--no-cleanup)"
    elif [[ -n "$RECOVER_ID" ]]; then
        log "Skipping staged model cleanup (targeted --recover-id mode)"
    elif [[ "$all_ok" -eq 1 ]]; then
        if remove_known_staged_models; then
            cleanup_done="true"
        else
            all_ok=0
        fi
    else
        log "Refusing staged model cleanup because at least one run failed pull, verification, or had canonical conflicts"
    fi

    local free_after=""
    free_after=$(board_free_bytes 2>/dev/null || true)
    for rname in "${verified_runs[@]+"${verified_runs[@]}"}"; do
        update_recovered_board_json "$RUNS_REAL/$rname/board.json" "$RUNS_REAL/$rname" "$cleanup_done" "$free_after"
    done

    [[ "$all_ok" -eq 1 ]]
}

if [[ "$RECOVER_ONLY" -eq 1 ]]; then
    recover_runs || exit 1
    FREE_NOW=$(board_free_bytes 2>/dev/null || echo "unknown")
    log "Recovery complete; board free space: ${FREE_NOW} bytes"
    exit 0
fi

# Non-recovery pilot mode requires host tools, git, runner, cases, and pinned archive
for cmd in git stat tar head wc; do
    command -v "$cmd" >/dev/null 2>&1 || die "Required host command missing: $cmd"
done
[[ -f "tools/pilot.py" ]] || die "Missing tools/pilot.py"
[[ -f "$CASES_PATH" ]] || die "Missing cases file: $CASES_PATH"
[[ -f ".local/cache/arm64.tar.gz" ]] || die "Missing .local/cache/arm64.tar.gz (run tools/prepare.sh first)"
[[ ${#FORMATS[@]} -gt 0 ]] || die "No model formats specified"

ARM64_TAR_SHA=$(sha256_file ".local/cache/arm64.tar.gz")
[[ "$ARM64_TAR_SHA" == "$PINNED_ARM64_TAR_SHA" ]] || \
    die ".local/cache/arm64.tar.gz SHA-256 mismatch ($ARM64_TAR_SHA != $PINNED_ARM64_TAR_SHA)"

if [[ ! -f ".local/tools/arm64/llama-server" ]]; then
    mkdir -p -- ".local/tools/arm64"
    tar -xzf ".local/cache/arm64.tar.gz" --strip-components=1 -C ".local/tools/arm64"
fi
EXPECTED_SERVER_SHA=$(sha256_file ".local/tools/arm64/llama-server")
mkdir -p -- .local/cache

GIT_HEAD=$(git rev-parse HEAD)
if [[ -n "$(git status --porcelain)" ]]; then
    GIT_DIRTY=true
    REVISION="${GIT_HEAD}-dirty"
else
    GIT_DIRTY=false
    REVISION="$GIT_HEAD"
fi
RUNNER_SHA=$(sha256_file "tools/pilot.py")
BOARD_SCRIPT_SHA=$(sha256_file "$SCRIPT_PATH")
SOURCE_CASES_SHA=$(sha256_file "$CASES_PATH")
log "Git revision: $REVISION (dirty=$GIT_DIRTY)"

EFFECTIVE_CASES_PATH="$CASES_PATH"
if [[ "$FIRST_CASES" -gt 0 ]]; then
    EFFECTIVE_CASES_PATH=".local/cache/board-cases-first${FIRST_CASES}.jsonl"
    head -n "$FIRST_CASES" -- "$CASES_PATH" >"$EFFECTIVE_CASES_PATH"
fi
CASES_COUNT=$(wc -l <"$EFFECTIVE_CASES_PATH" | tr -d ' ')
[[ "$CASES_COUNT" =~ ^[1-9][0-9]*$ ]] || die "Cases file is empty: $EFFECTIVE_CASES_PATH"
if [[ "$FIRST_CASES" -gt 0 && "$CASES_COUNT" -ne "$FIRST_CASES" ]]; then
    die "Requested --first-cases $FIRST_CASES, but only found $CASES_COUNT lines in $CASES_PATH"
fi
EFFECTIVE_CASES_SHA=$(sha256_file "$EFFECTIVE_CASES_PATH")

declare -A MODEL_REALPATH MODEL_BYTES MODEL_SHA
for fmt in "${FORMATS[@]}"; do
    validate_format "$fmt"
    host_link=".local/models/${fmt}.gguf"
    [[ -e "$host_link" ]] || die "Model missing on host: $host_link"
    resolved=$(readlink -f -- "$host_link")
    [[ -f "$resolved" ]] || die "Resolved model is not a regular file: $resolved"
    bytes=$(stat -c '%s' -- "$resolved")
    [[ "$bytes" =~ ^[1-9][0-9]*$ ]] || die "Resolved model is empty: $resolved"
    sha=$(sha256_file "$resolved")
    MODEL_REALPATH["$fmt"]="$resolved"
    MODEL_BYTES["$fmt"]="$bytes"
    MODEL_SHA["$fmt"]="$sha"
    log "Verified host model [$fmt]: $resolved (${bytes} bytes, sha256=${sha:0:12}...)"
done

[[ -n "$SUFFIX" ]] || SUFFIX="$(date -u +%Y%m%dT%H%M%SZ)-$$"
validate_token "--suffix" "$SUFFIX"

adb_cmd shell "mkdir -p -- '$REMOTE_DIR/bin' '$REMOTE_DIR/data' '$REMOTE_DIR/models' '$REMOTE_DIR/runs'"
recover_runs || die "Unverified prior board run(s) remain; resolve recovery before starting a new run"

# Select and verify runtime on board without modifying PROTECTED_RUNTIME_DIR
REMOTE_SERVER="$DEFAULT_BOARD_SERVER"
REMOTE_RUNTIME_DIR="$PROTECTED_RUNTIME_DIR"
NEED_INSTALL=0

if [[ "$REINSTALL_RUNTIME" -eq 1 ]]; then
    NEED_INSTALL=1
else
    SERVER_PROBE=$(adb_cmd shell "if [ -x '$DEFAULT_BOARD_SERVER' ]; then echo PRESENT; else echo ABSENT; fi" | tr -d '\r\n') || \
        die "Failed to probe default board runtime at $DEFAULT_BOARD_SERVER"
    if [[ "$SERVER_PROBE" == "ABSENT" ]]; then
        log "Default runtime not found at $DEFAULT_BOARD_SERVER; installing into $REMOTE_DIR/runtime-b13729"
        NEED_INSTALL=1
    elif [[ "$SERVER_PROBE" == "PRESENT" ]]; then
        BOARD_SERVER_SHA=$(board_sha256 "$DEFAULT_BOARD_SERVER") || \
            die "Could not hash default board runtime at $DEFAULT_BOARD_SERVER"
        if [[ "$BOARD_SERVER_SHA" != "$EXPECTED_SERVER_SHA" ]]; then
            log "Default runtime hash mismatch; installing clean runtime in $REMOTE_DIR/runtime-b13729"
            NEED_INSTALL=1
        fi
    else
        die "Unexpected probe result for $DEFAULT_BOARD_SERVER: '$SERVER_PROBE'"
    fi
fi

if [[ "$NEED_INSTALL" -eq 1 ]]; then
    REMOTE_RUNTIME_DIR="$REMOTE_DIR/runtime-b13729"
    REMOTE_SERVER="$REMOTE_RUNTIME_DIR/llama-server"
    [[ "$REMOTE_RUNTIME_DIR" != "$PROTECTED_RUNTIME_DIR" ]] || die "Refusing to modify $PROTECTED_RUNTIME_DIR"
    FREE_NOW=$(board_free_bytes) || die "Could not read board free space"
    TAR_BYTES=$(stat -c '%s' -- ".local/cache/arm64.tar.gz")
    REQ_RUNTIME_BYTES=$(( TAR_BYTES * 5 + MIN_FREE_MIB * 1024 * 1024 ))
    (( FREE_NOW >= REQ_RUNTIME_BYTES )) || \
        die "Insufficient board space to install runtime (${FREE_NOW} < ${REQ_RUNTIME_BYTES} bytes)"
    RUNTIME_TAG="${SUFFIX}-$$"
    REMOTE_TAR="$REMOTE_DIR/runtime-b13729.tar.gz.partial-${RUNTIME_TAG}"
    REMOTE_STAGE_DIR="$REMOTE_DIR/runtime-b13729.new-${RUNTIME_TAG}"
    log "Staging verified arm64 runtime archive to $REMOTE_TAR"
    if ! adb_cmd push ".local/cache/arm64.tar.gz" "$REMOTE_TAR" >/dev/null; then
        adb_cmd shell "rm -f -- '$REMOTE_TAR'" >/dev/null 2>&1 || true
        die "Failed to push runtime archive to $REMOTE_TAR"
    fi
    if ! BOARD_TAR_SHA=$(board_sha256 "$REMOTE_TAR"); then
        adb_cmd shell "rm -f -- '$REMOTE_TAR'" >/dev/null 2>&1 || true
        die "Failed to hash staged runtime archive at $REMOTE_TAR"
    fi
    if [[ "$BOARD_TAR_SHA" != "$PINNED_ARM64_TAR_SHA" ]]; then
        adb_cmd shell "rm -f -- '$REMOTE_TAR'" >/dev/null 2>&1 || true
        die "Staged runtime archive SHA-256 mismatch on board ($BOARD_TAR_SHA != $PINNED_ARM64_TAR_SHA)"
    fi
    if ! adb_cmd shell "rm -rf -- '$REMOTE_STAGE_DIR' && mkdir -p -- '$REMOTE_STAGE_DIR' && tar -xzf '$REMOTE_TAR' --strip-components=1 -C '$REMOTE_STAGE_DIR' && rm -rf -- '$REMOTE_RUNTIME_DIR' && mv -- '$REMOTE_STAGE_DIR' '$REMOTE_RUNTIME_DIR' && rm -f -- '$REMOTE_TAR'"; then
        adb_cmd shell "rm -rf -- '$REMOTE_STAGE_DIR' '$REMOTE_TAR'" >/dev/null 2>&1 || true
        die "Failed to extract staged runtime archive from $REMOTE_TAR"
    fi
fi

BOARD_SERVER_SHA=$(board_sha256 "$REMOTE_SERVER") || die "Could not hash board llama-server at $REMOTE_SERVER"
[[ "$BOARD_SERVER_SHA" == "$EXPECTED_SERVER_SHA" ]] || \
    die "Board llama-server SHA-256 mismatch ($BOARD_SERVER_SHA != $EXPECTED_SERVER_SHA)"
log "Verified board llama-server: $REMOTE_SERVER (sha256=${BOARD_SERVER_SHA:0:12}...)"

# Stage unchanged tools/pilot.py and cases JSONL via .partial files and verify SHA-256
REMOTE_PILOT="$REMOTE_DIR/bin/pilot.py"
CASES_BASENAME=$(basename -- "$EFFECTIVE_CASES_PATH")
validate_token "cases filename" "$CASES_BASENAME"
REMOTE_CASES="$REMOTE_DIR/data/$CASES_BASENAME"

adb_cmd push "tools/pilot.py" "${REMOTE_PILOT}.partial" >/dev/null
[[ "$(board_sha256 "${REMOTE_PILOT}.partial" || true)" == "$RUNNER_SHA" ]] || \
    die "Board pilot.py SHA-256 mismatch after push"
adb_cmd shell "mv -f -- '${REMOTE_PILOT}.partial' '$REMOTE_PILOT' && chmod 755 -- '$REMOTE_PILOT'"

adb_cmd push "$EFFECTIVE_CASES_PATH" "${REMOTE_CASES}.partial" >/dev/null
[[ "$(board_sha256 "${REMOTE_CASES}.partial" || true)" == "$EFFECTIVE_CASES_SHA" ]] || \
    die "Board cases SHA-256 mismatch after push"
adb_cmd shell "mv -f -- '${REMOTE_CASES}.partial' '$REMOTE_CASES'"
log "Staged pilot.py (${RUNNER_SHA:0:12}...) and cases (${EFFECTIVE_CASES_SHA:0:12}..., ${CASES_COUNT} cases)"

OVERALL_RC=0
MIN_RESERVE_BYTES=$(( MIN_FREE_MIB * 1024 * 1024 ))

write_board_json() {
    local out_path=$1
    OUT_PATH="$out_path" \
    RUN_ID="$RUN_ID" \
    FMT="$fmt" \
    SAMPLE="$SAMPLE" RUN_STATE="$RUN_STATE" \
    GIT_HEAD="$GIT_HEAD" \
    GIT_DIRTY="$GIT_DIRTY" \
    REVISION="$REVISION" \
    BOARD_SCRIPT_SHA="$BOARD_SCRIPT_SHA" \
    RUNNER_SHA="$RUNNER_SHA" \
    CASES_PATH="$CASES_PATH" \
    SOURCE_CASES_SHA="$SOURCE_CASES_SHA" \
    EFFECTIVE_CASES_PATH="$EFFECTIVE_CASES_PATH" \
    EFFECTIVE_CASES_SHA="$EFFECTIVE_CASES_SHA" \
    CASES_COUNT="$CASES_COUNT" \
    FIRST_CASES="$FIRST_CASES" \
    ARM64_TAR_SHA="$ARM64_TAR_SHA" \
    BOARD_SERVER_SHA="$BOARD_SERVER_SHA" \
    HOST_MODEL="$HOST_MODEL" \
    M_SHA="$M_SHA" \
    M_BYTES="$M_BYTES" \
    ADB_SERIAL="$ADB_SERIAL" \
    DEVICE_MODEL="$DEVICE_MODEL" \
    BOARD_ARCH="$BOARD_ARCH" \
    BOARD_KERNEL="$BOARD_KERNEL" \
    REMOTE_DIR="$REMOTE_DIR" \
    REMOTE_SERVER="$REMOTE_SERVER" \
    REMOTE_RUN_DIR="$REMOTE_RUN_DIR" \
    THREADS="$THREADS" \
    REPEATS="$REPEATS" \
    TIMEOUT="$TIMEOUT" \
    FREE_BEFORE="$FREE_BEFORE" \
    FREE_STAGE="$FREE_STAGE" \
    FREE_AFTER="$FREE_AFTER" \
    PUSH_MS="$PUSH_MS" \
    PILOT_WALL_MS="$PILOT_WALL_MS" \
    PULL_MS="$PULL_MS" \
    PILOT_RC="$PILOT_RC" \
    PULL_SUCCEEDED="$PULL_SUCCEEDED" \
    PULL_VERIFIED="$PULL_VERIFIED" \
    STAGED_REMOVED="$STAGED_REMOVED" \
    python3 - <<'PYEOF'
import datetime, json, os
from pathlib import Path

env = os.environ
free_after = int(env["FREE_AFTER"])
info = {
    "run_id": env["RUN_ID"],
    "format": env["FMT"],
    "state": env["RUN_STATE"],
    "sample": env["SAMPLE"],
    "dev_hardware_pilot": env["SAMPLE"] == "dev",
    "utc_recorded": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "git_head": env["GIT_HEAD"],
    "git_dirty": env["GIT_DIRTY"] == "true",
    "revision": env["REVISION"],
    "board_script_sha256": env["BOARD_SCRIPT_SHA"],
    "runner_sha256": env["RUNNER_SHA"],
    "cases_source_path": env["CASES_PATH"],
    "cases_source_sha256": env["SOURCE_CASES_SHA"],
    "cases_effective_path": env["EFFECTIVE_CASES_PATH"],
    "cases_effective_sha256": env["EFFECTIVE_CASES_SHA"],
    "cases_count": int(env["CASES_COUNT"]),
    "first_cases_limit": int(env["FIRST_CASES"]),
    "arm64_archive_sha256": env["ARM64_TAR_SHA"],
    "server_sha256": env["BOARD_SERVER_SHA"],
    "host_model_symlink": f".local/models/{env['FMT']}.gguf",
    "host_model_realpath": env["HOST_MODEL"],
    "model_sha256": env["M_SHA"],
    "model_bytes": int(env["M_BYTES"]),
    "device_serial": env["ADB_SERIAL"],
    "device_model": env["DEVICE_MODEL"],
    "device_arch": env["BOARD_ARCH"],
    "device_kernel": env["BOARD_KERNEL"],
    "remote_dir": env["REMOTE_DIR"],
    "remote_server": env["REMOTE_SERVER"],
    "remote_run_dir": env["REMOTE_RUN_DIR"],
    "threads": int(env["THREADS"]),
    "repeats": int(env["REPEATS"]),
    "timeout_s": int(env["TIMEOUT"]),
    "disk_free_before_bytes": int(env["FREE_BEFORE"]),
    "disk_free_during_bytes": int(env["FREE_STAGE"]),
    "disk_free_after_cleanup_bytes": None if free_after < 0 else free_after,
    "stage_push_and_verify_ms": int(env["PUSH_MS"]),
    "pilot_wall_ms": int(env["PILOT_WALL_MS"]),
    "pull_ms": int(env["PULL_MS"]),
    "pilot_exit_code": int(env["PILOT_RC"]),
    "pull_succeeded": env["PULL_SUCCEEDED"] == "true",
    "pull_verified_sha256": env["PULL_VERIFIED"] == "true",
    "staged_model_removed": env["STAGED_REMOVED"] == "true",
}
Path(env["OUT_PATH"]).write_text(json.dumps(info, indent=2) + "\n")
PYEOF
}

for fmt in "${FORMATS[@]}"; do
    RUN_ID="uno-${fmt}-${SUFFIX}"
    LOCAL_RUN_DIR="$RUNS_REAL/$RUN_ID"
    REMOTE_RUN_DIR="$REMOTE_DIR/runs/$RUN_ID"
    REMOTE_MODEL="$REMOTE_DIR/models/${fmt}.gguf"
    REMOTE_MODEL_PARTIAL="${REMOTE_MODEL}.partial"
    HOST_MODEL="${MODEL_REALPATH[$fmt]}"
    M_BYTES="${MODEL_BYTES[$fmt]}"
    M_SHA="${MODEL_SHA[$fmt]}"

    [[ ! -e "$LOCAL_RUN_DIR" ]] || die "Local run directory already exists: $LOCAL_RUN_DIR"

    FREE_BEFORE=$(board_free_bytes) || die "Could not read board free space"
    REQUIRED_BYTES=$(( M_BYTES + MIN_RESERVE_BYTES ))
    if (( FREE_BEFORE < REQUIRED_BYTES )); then
        die "Insufficient free space on /home/arduino for $fmt: avail=${FREE_BEFORE} bytes, required=${REQUIRED_BYTES} bytes (model=${M_BYTES} + reserve=${MIN_RESERVE_BYTES})"
    fi

    log "=== [$RUN_ID] Staging $fmt (${M_BYTES} bytes; board free=${FREE_BEFORE} bytes) ==="
    T_PUSH_START=$(now_ms)
    adb_cmd push "$HOST_MODEL" "$REMOTE_MODEL_PARTIAL" >/dev/null
    BOARD_MODEL_SHA=$(board_sha256 "$REMOTE_MODEL_PARTIAL" || true)
    if [[ "$BOARD_MODEL_SHA" != "$M_SHA" ]]; then
        adb_cmd shell "rm -f -- '$REMOTE_MODEL_PARTIAL'" >/dev/null 2>&1 || true
        die "Board model SHA-256 mismatch for $fmt ($BOARD_MODEL_SHA != $M_SHA)"
    fi
    adb_cmd shell "mv -f -- '$REMOTE_MODEL_PARTIAL' '$REMOTE_MODEL'"
    T_PUSH_END=$(now_ms)
    PUSH_MS=$(( T_PUSH_END - T_PUSH_START ))
    FREE_STAGE=$(board_free_bytes) || die "Could not read board free space after staging"
    log "[$RUN_ID] Model verified on board in ${PUSH_MS} ms (free during run=${FREE_STAGE} bytes)"

    HOST_CONSOLE_TMP=$(mktemp)
    TMP_PATHS+=("$HOST_CONSOLE_TMP")
    T_RUN_START=$(now_ms)
    set +e
    adb_cmd shell "LD_LIBRARY_PATH='$REMOTE_RUNTIME_DIR'\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} \
        python3 '$REMOTE_PILOT' \
            --server '$REMOTE_SERVER' \
            --model '$REMOTE_MODEL' \
            --cases '$REMOTE_CASES' \
            --out '$REMOTE_RUN_DIR' \
            --threads '$THREADS' \
            --repeats '$REPEATS' \
            --timeout '$TIMEOUT' \
            --sample '$SAMPLE' --revision '$REVISION'; \
        rc=\$?; mkdir -p -- '$REMOTE_RUN_DIR'; printf '%s\n' \"\$rc\" > '$REMOTE_RUN_DIR/exit_code.txt'; exit \"\$rc\"" \
        2>&1 | tee "$HOST_CONSOLE_TMP"
    PILOT_RC=${PIPESTATUS[0]}
    T_RUN_END=$(now_ms)
    PILOT_WALL_MS=$(( T_RUN_END - T_RUN_START ))

    BOARD_ONLINE=1
    if [[ "$(adb_cmd get-state 2>/dev/null || true)" != "device" ]]; then
        log "WARNING: [$RUN_ID] ADB dropped during execution; waiting up to ${RECONNECT_WAIT}s for device..."
        adb_wait=("$ADB_BIN")
        [[ -z "$ADB_SERIAL" ]] || adb_wait+=(-s "$ADB_SERIAL")
        adb_wait+=(wait-for-device)
        if (( RECONNECT_WAIT > 0 )) && timeout "$RECONNECT_WAIT" "${adb_wait[@]}" >/dev/null 2>&1; then
            BOARD_ONLINE=1
        else
            BOARD_ONLINE=0
        fi
    fi

    PULL_SUCCEEDED=false
    PULL_VERIFIED=false
    PULL_CONFLICT=false
    STAGED_REMOVED=false
    CLEANUP_FAILED=false
    QUARANTINE_DIR=""
    FREE_AFTER=-1
    PULL_MS=0

    if [[ "$BOARD_ONLINE" -eq 1 ]]; then
        TMP_PULL_PARENT=$(mktemp -d "$RUNS_REAL/.pull-XXXXXX")
        TMP_PATHS+=("$TMP_PULL_PARENT")
        T_PULL_START=$(now_ms)
        adb_cmd pull "$REMOTE_RUN_DIR" "$TMP_PULL_PARENT" >/dev/null 2>&1
        PULL_RC=$?
        T_PULL_END=$(now_ms)
        PULL_MS=$(( T_PULL_END - T_PULL_START ))
        if [[ "$PULL_RC" -eq 0 && -d "$TMP_PULL_PARENT/$RUN_ID" ]]; then
            PULL_SUCCEEDED=true
            if verify_pulled_dir "$REMOTE_RUN_DIR" "$TMP_PULL_PARENT/$RUN_ID"; then
                if copy_verified_files "$TMP_PULL_PARENT/$RUN_ID" "$LOCAL_RUN_DIR"; then
                    PULL_VERIFIED=true
                    if [[ "$NO_CLEANUP" -eq 0 ]]; then
                        if ! check_no_orphan_processes; then
                            log "ERROR: [$RUN_ID] Possible running pilot/llama-server detected or check failed; refusing staged model cleanup"
                            CLEANUP_FAILED=true
                        elif adb_cmd shell "rm -f -- '$REMOTE_MODEL' '$REMOTE_MODEL_PARTIAL'" >/dev/null 2>&1 && \
                             remote_paths_absent "$REMOTE_MODEL" "$REMOTE_MODEL_PARTIAL"; then
                            STAGED_REMOVED=true
                        else
                            log "WARNING: [$RUN_ID] Could not positively confirm removal of '$REMOTE_MODEL' and '$REMOTE_MODEL_PARTIAL'"
                            CLEANUP_FAILED=true
                        fi
                    fi
                    FREE_AFTER_RAW=$(board_free_bytes 2>/dev/null || true)
                    [[ "$FREE_AFTER_RAW" =~ ^[0-9]+$ ]] && FREE_AFTER="$FREE_AFTER_RAW"
                else
                    PULL_CONFLICT=true
                    log "WARNING: [$RUN_ID] Verified pull conflicted with existing canonical files; keeping staged model on board"
                fi
            else
                quarantine_unverified_dir "$TMP_PULL_PARENT/$RUN_ID" "$RUN_ID"
                QUARANTINE_DIR="$LAST_QUARANTINE_DIR"
                log "WARNING: [$RUN_ID] Pulled files failed SHA-256 verification; quarantined outside canonical run and keeping staged model on board"
            fi
        fi
        rm -rf -- "$TMP_PULL_PARENT"
    fi
    set -e

    mkdir -p -- "$LOCAL_RUN_DIR"
    mv -f -- "$HOST_CONSOLE_TMP" "$LOCAL_RUN_DIR/console.log"
    if [[ -f "$LOCAL_RUN_DIR/exit_code.txt" ]]; then
        BOARD_RC=$(tr -d '\r\n ' <"$LOCAL_RUN_DIR/exit_code.txt")
        [[ "$BOARD_RC" =~ ^[0-9]+$ ]] && PILOT_RC="$BOARD_RC"
    fi

    RUN_STATE="completed"
    if [[ "$PULL_SUCCEEDED" != "true" ]]; then
        RUN_STATE="interrupted_adb_disconnect"
    elif [[ "$PULL_CONFLICT" == "true" ]]; then
        RUN_STATE="pull_conflict"
    elif [[ "$PULL_VERIFIED" != "true" ]]; then
        RUN_STATE="pull_unverified"
    elif [[ "$PILOT_RC" -ne 0 ]]; then
        RUN_STATE="failed_on_board"
    fi

    write_board_json "$LOCAL_RUN_DIR/board.json"
    if [[ -n "$QUARANTINE_DIR" ]]; then
        BJSON_PATH="$LOCAL_RUN_DIR/board.json" QDIR="$QUARANTINE_DIR" python3 - <<'PYEOF'
import json, os
from pathlib import Path
p = Path(os.environ["BJSON_PATH"])
data = json.loads(p.read_text())
data["quarantine_dir"] = os.environ["QDIR"]
p.write_text(json.dumps(data, indent=2) + "\n")
PYEOF
    fi

    if [[ "$PULL_SUCCEEDED" != "true" ]]; then
        log "ERROR: [$RUN_ID] Board disconnected before pull; console log preserved at runs/$RUN_ID. Reconnect and run 'tools/board.sh --recover-id $SUFFIX'."
        OVERALL_RC=1
        break
    elif [[ "$PULL_CONFLICT" == "true" ]]; then
        log "ERROR: [$RUN_ID] Verified pull conflicted with existing canonical files; staged model retained on board."
        OVERALL_RC=1
        break
    elif [[ "$PULL_VERIFIED" != "true" ]]; then
        log "ERROR: [$RUN_ID] Pull could not be verified; unverified files quarantined and staged model retained on board."
        OVERALL_RC=1
        break
    elif [[ "$CLEANUP_FAILED" == "true" ]]; then
        log "ERROR: [$RUN_ID] Staged model cleanup could not be confirmed; stopping before next format."
        OVERALL_RC=1
        break
    elif [[ "$PILOT_RC" -ne 0 ]]; then
        log "WARNING: [$RUN_ID] pilot.py exited with status $PILOT_RC (artifacts preserved at runs/$RUN_ID)"
        OVERALL_RC=1
    else
        log "[$RUN_ID] Completed in ${PILOT_WALL_MS} ms; verified pull at runs/$RUN_ID (staged_removed=${STAGED_REMOVED}, free=${FREE_AFTER} bytes)"
    fi
done

exit "$OVERALL_RC"
