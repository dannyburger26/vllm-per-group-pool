#!/usr/bin/env bash
# Automated MTP-vs-DSpark prefix-cache A/B: N runs each, same weights, same
# dataset, same concurrency, cold start every time.
#
#   bash ab_runs.sh [runs_per_config] [short_limit] [full_limit] [run_full 0|1]
#
# Defaults: 2 runs each, 300 requests. Writes a summary table to
# /hpfs/huawei/yfb/ab_summary_<timestamp>.txt and keeps every report.

set -uo pipefail

RUNS="${1:-2}"
LIMIT_SHORT="${2:-300}"
LIMIT_FULL="${3:-2300}"
FULL="${4:-1}"
LIMIT=$LIMIT_SHORT
BASE=/hpfs/huawei/yfb
EVAL=$BASE/dspark-eval-scripts
SUMMARY=$BASE/ab_summary_$(date +%Y%m%d_%H%M).txt
: > "$SUMMARY"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$SUMMARY"; }

pods() { sudo kubectl get pods -n lql -o name | grep -- '-yfb-mtp-nocache-' | cut -d/ -f2; }
ips()  { sudo kubectl get pod -n lql -o wide | grep mtp-nocache | awk '{print $6}'; }

kill_engines() {
  for p in $(pods); do
    sudo kubectl exec "$p" -n lql -- bash -c \
      'pkill -9 -f "VLLM::Engine[C]ore"; pkill -9 -f "vllm serv[e]"; pkill -9 -f "Worker_DP[0-9]"' 2>/dev/null
  done
  sleep 8
}

wait_ready() {
  local n
  for _ in $(seq 1 80); do
    n=0
    for ip in $(ips); do
      [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" = "200" ] && n=$((n+1))
    done
    [ "$n" = "4" ] && return 0
    sleep 30
  done
  return 1
}

one_run() {
  local tag=$1 dir=$2
  log "=== $tag : $dir ==="

  kill_engines
  cd "$dir" || return 1
  sudo bash proxy.sh stop >/dev/null 2>&1
  sudo rm -f pnode/master*.ip dnode/master*.ip
  yes y | sudo bash vllm.sh start >/dev/null 2>&1

  if ! wait_ready; then
    log "$tag FAILED: engines not ready"
    return 1
  fi

  local m d1 d2 cap
  m=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep pnode | grep master | awk '{print $6}')
  d1=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep dnode | head -1 | awk '{print $6}')
  d2=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep dnode | tail -1 | awk '{print $6}')
  cap=$(grep -ah "NPU KV cache size" "$(ls -t "$dir"/pnode/*.log | head -1)" 2>/dev/null | tail -1 | grep -oE '[0-9,]+ tokens' | head -1)
  log "$tag capacity=$cap master=$m dnode=$d1,$d2"

  yes y | sudo bash proxy.sh start >/dev/null 2>&1
  sleep 5

  cd "$EVAL" || return 1
  sudo env RUN_TAG="$tag" DATASET=79dw4_full \
    SERVICE_URL="http://$m:8000" PREFLIGHT_URL="http://$m:7100" \
    METRICS_URLS="http://$d1:7100,http://$d2:7100" \
    MODEL=TeleChat3-285B CONCURRENT=100 TEMPERATURE=0.8 TIMEOUT=1000 \
    PAYLOAD_MAX_TOKENS=65536 LIMIT="$LIMIT" \
    bash scripts/exp/tatest_pod_replay.sh > "/tmp/$tag.log" 2>&1

  local hit fail al
  hit=$(grep -aE "缓存命中率" "/tmp/$tag.log" | tail -1)
  fail=$(grep -acE "HTTP 500|连接错误|请求超时" "/tmp/$tag.log")
  al=$(grep -aoE "AL = [0-9.]+" "/tmp/$tag.log" | tail -1)
  local oom
  oom=$(grep -ac "out of memory" "$(ls -t "$dir"/pnode/*.log | head -1)" 2>/dev/null)
  log "$tag $hit | 失败行数=$fail | $al | OOM=$oom"
}

# Phase 1: short runs, RUNS each, for variance.
LIMIT=$LIMIT_SHORT
for i in $(seq 1 "$RUNS"); do
  one_run "mtp_r$i" "$BASE/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-mtp"
done
for i in $(seq 1 "$RUNS"); do
  one_run "dsprk_r$i" "$BASE/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark"
done

# Phase 2: one full-dataset run each (2300 requests, ~4h apiece).
if [ "$FULL" = "1" ]; then
  LIMIT=$LIMIT_FULL
  one_run "mtp_full" "$BASE/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-mtp"
  one_run "dsprk_full" "$BASE/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark"
fi

log "=== 汇总 ==="
grep -aE "^\[.*\] (mtp|dsprk)_(r[0-9]+|full)" "$SUMMARY" | sed 's/^\[[0-9:]*\] //'
log "summary: $SUMMARY"
