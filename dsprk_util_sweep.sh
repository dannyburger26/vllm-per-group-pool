#!/usr/bin/env bash
# DSpark prefix-cache hit rate vs gpu_memory_utilization.
#
#   bash dsprk_util_sweep.sh "0.90 0.95" [limit]
#
# Each util gets one cold-start 300-request replay. The template's
# --gpu-memory-utilization is rewritten before each run; everything else
# (weights, dataset, concurrency, per-group pools) stays fixed.

set -uo pipefail

UTILS="${1:-0.90 0.95}"
LIMIT="${2:-300}"
BASE=/hpfs/huawei/yfb
EVAL=$BASE/dspark-eval-scripts
DIR=$BASE/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark
SUMMARY=$BASE/dsprk_util_$(date +%Y%m%d_%H%M).txt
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

for util in $UTILS; do
  tag="dsprk_u${util/./}"
  log "=== $tag : util=$util ==="

  for d in pnode dnode; do
    sudo sed -i -E "s|--gpu-memory-utilization [0-9.]+|--gpu-memory-utilization $util|" "$DIR/$d/run_dp_template.sh"
  done
  log "$tag template: $(grep -hoE 'gpu-memory-utilization [0-9.]+' "$DIR/pnode/run_dp_template.sh")"

  kill_engines
  cd "$DIR" || continue
  sudo bash proxy.sh stop >/dev/null 2>&1
  sudo rm -f pnode/master*.ip dnode/master*.ip
  yes y | sudo bash vllm.sh start >/dev/null 2>&1

  if ! wait_ready; then
    log "$tag FAILED: engines not ready"
    continue
  fi

  m=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep pnode | grep master | awk '{print $6}')
  d1=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep dnode | head -1 | awk '{print $6}')
  d2=$(sudo kubectl get pod -n lql -o wide | grep mtp-nocache | grep dnode | tail -1 | awk '{print $6}')
  cap=$(grep -ah "NPU KV cache size" "$(ls -t "$DIR"/pnode/*.log | head -1)" 2>/dev/null | tail -1 | grep -oE '[0-9,]+ tokens' | head -1)
  pool=$(grep -ah "Per-group KV pools enabled" "$(ls -t "$DIR"/pnode/*.log | head -1)" 2>/dev/null | tail -1 | grep -oE '\[[0-9, ]+\]')
  log "$tag capacity=$cap pools=$pool"

  yes y | sudo bash proxy.sh start >/dev/null 2>&1
  sleep 5

  cd "$EVAL" || continue
  sudo env RUN_TAG="$tag" DATASET=79dw4_full \
    SERVICE_URL="http://$m:8000" PREFLIGHT_URL="http://$m:7100" \
    METRICS_URLS="http://$d1:7100,http://$d2:7100" \
    MODEL=TeleChat3-285B CONCURRENT=100 TEMPERATURE=0.8 TIMEOUT=1000 \
    PAYLOAD_MAX_TOKENS=65536 LIMIT="$LIMIT" \
    bash scripts/exp/tatest_pod_replay.sh > "/tmp/$tag.log" 2>&1

  hit=$(grep -aE "缓存命中率" "/tmp/$tag.log" | tail -1)
  al=$(grep -aoE "AL = [0-9.]+" "/tmp/$tag.log" | tail -1)
  oom=$(grep -ac "out of memory" "$(ls -t "$DIR"/pnode/*.log | head -1)" 2>/dev/null)
  log "$tag $hit | $al | OOM=$oom"
done

log "=== 汇总 ==="
grep -aE "^\[.*\] dsprk_u" "$SUMMARY" | sed 's/^\[[0-9:]*\] //'
log "summary: $SUMMARY"
