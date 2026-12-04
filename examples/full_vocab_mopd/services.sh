#!/usr/bin/env bash
# Start Mooncake metadata/master/store services. Source from a launcher or run directly.
service_pids=()

cleanup_services() {
    for pid in "${service_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait "${service_pids[@]}" 2>/dev/null || true
}

wait_service() {
    local host=$1 port=$2 pid=$3
    for ((i = 0; i < 60; i++)); do
        kill -0 "$pid" 2>/dev/null || { echo "Service exited before $host:$port was ready" >&2; return 1; }
        (echo > "/dev/tcp/$host/$port") 2>/dev/null && return 0
        sleep 1
    done
    echo "Timed out waiting for $host:$port" >&2
    return 1
}

start_mooncake() {
    local head_ip=$1 node_ip=$2 log_dir=$3 protocol=${4:-tcp} device=${5:-} pool_size=${6:-4gb}
    mkdir -p "$log_dir"
    export MOONCAKE_TE_META_DATA_SERVER="http://$head_ip:50051/metadata"
    export MOONCAKE_MASTER="$head_ip:50052" MOONCAKE_LOCAL_HOSTNAME="$node_ip"
    export MC_TCP_BIND_ADDRESS="$node_ip" MOONCAKE_PROTOCOL="$protocol" MOONCAKE_DEVICE="$device"
    export MOONCAKE_GLOBAL_SEGMENT_SIZE=0 MOONCAKE_LOCAL_BUFFER_SIZE=0
    for key in MOONCAKE_TE_META_DATA_SERVER MOONCAKE_MASTER MOONCAKE_LOCAL_HOSTNAME MC_TCP_BIND_ADDRESS \
               MOONCAKE_PROTOCOL MOONCAKE_DEVICE MOONCAKE_GLOBAL_SEGMENT_SIZE MOONCAKE_LOCAL_BUFFER_SIZE; do
        printf 'export %s=%q\n' "$key" "${!key}"
    done > "$log_dir/mooncake.env"

    if [[ "$node_ip" == "$head_ip" ]]; then
        python -m mooncake.http_metadata_server --port 50051 > "$log_dir/mooncake-metadata.log" 2>&1 &
        service_pids+=("$!"); wait_service "$head_ip" 50051 "$!"
        mooncake_master --port 50052 --allow_evict_soft_pinned_objects=false > "$log_dir/mooncake-master.log" 2>&1 &
        service_pids+=("$!"); wait_service "$head_ip" 50052 "$!"
    fi
    MOONCAKE_GLOBAL_SEGMENT_SIZE="$pool_size" python -m mooncake.mooncake_store_service --port 50053 \
        > "$log_dir/mooncake-store.log" 2>&1 &
    service_pids+=("$!"); wait_service "$node_ip" 50053 "$!"
}

trap cleanup_services EXIT

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    start_mooncake "${1:?HEAD_IP}" "${2:?LOCAL_IP}" "${3:?LOG_DIR}" "${4:-tcp}" "${5:-}" "${6:-4gb}"
    echo "Mooncake ready. Keep this process running alongside Ray."
    wait "${service_pids[@]}"
fi
