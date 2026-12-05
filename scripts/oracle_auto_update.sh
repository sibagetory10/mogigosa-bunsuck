#!/usr/bin/env bash
# GitHub origin/main 변경 감지 시 자동으로 fast-forward pull 및 mogigosa.service 재시작
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

LOCK_FILE="/tmp/mogigosa_autoupdate.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    exit 0
fi

git fetch origin main --quiet

LOCAL_HASH="$(git rev-parse HEAD)"
REMOTE_HASH="$(git rev-parse origin/main)"

if [ "$LOCAL_HASH" = "$REMOTE_HASH" ]; then
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 새 업데이트 감지: ${LOCAL_HASH:0:7} -> ${REMOTE_HASH:0:7}"
CHANGED_FILES="$(git diff --name-only "$LOCAL_HASH" "$REMOTE_HASH")"

UPDATE_PENDING_FILE="exam_db/.update_pending"
WORKER_STATE_FILE="exam_db/ingest_worker_state.json"
MAX_DRAIN_WAIT_SEC=600
DRAIN_START_TS="$(date +%s)"

_write_update_pending() {
    mkdir -p exam_db
    .venv/bin/python -c "
import json, os, pathlib
from datetime import datetime, timedelta, timezone
kst = timezone(timedelta(hours=9))
now_iso = datetime.now(kst).isoformat(timespec='seconds')
p = pathlib.Path('$UPDATE_PENDING_FILE')
prev = {}
if p.exists():
    try:
        prev = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        prev = {}
payload = {
    'created_at': prev.get('created_at') or now_iso,
    'heartbeat_at': now_iso,
    'pid': os.getpid(),
    'target_hash': '${REMOTE_HASH:0:7}',
}
tmp_p = p.with_name(p.name + '.tmp')
tmp_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
os.replace(tmp_p, p)
" 2>/dev/null || true
}

_is_ingest_running() {
    .venv/bin/python -c "
import json, os, pathlib, sys
p = pathlib.Path('$WORKER_STATE_FILE')
if not p.exists():
    sys.exit(1)
try:
    data = json.loads(p.read_text(encoding='utf-8'))
except Exception:
    sys.exit(1)
pid = int(data.get('pid') or 0)
running_cnt = int(data.get('running_count') or 0)
if pid <= 0 or running_cnt <= 0:
    sys.exit(1)
try:
    os.kill(pid, 0)
except ProcessLookupError:
    sys.exit(1)
except PermissionError:
    pass
sys.exit(0)
" 2>/dev/null
}

_write_update_pending
if _is_ingest_running; then
    echo "⏳ 현재 태깅 중인 회차가 있어 완료 시까지 다음 회차 시작을 보류하고 대기합니다 (최대 ${MAX_DRAIN_WAIT_SEC}초)..."
    while _is_ingest_running; do
        _write_update_pending
        NOW_TS="$(date +%s)"
        ELAPSED=$((NOW_TS - DRAIN_START_TS))
        if [ "$ELAPSED" -ge "$MAX_DRAIN_WAIT_SEC" ]; then
            echo "⏳ 회차 태깅이 ${MAX_DRAIN_WAIT_SEC}초 이상 진행 중 → 강제 중단 없이 이번 업데이트를 다음 1분 주기로 연기합니다."
            exit 0
        fi
        sleep 2
    done
    echo "✅ 진행 중이던 회차 태깅 완료 확인 → 안전 업데이트를 진행합니다."
fi

# data/curriculum_2022.json 로컬 변경이 남아 있으면 exam_db/ncic_standards.json으로 백업 후 원복해 pull 충돌 방지
if ! git diff --quiet -- data/curriculum_2022.json; then
    echo "🔄 data/curriculum_2022.json 로컬 성취기준을 exam_db/ncic_standards.json으로 자동 이관 중..."
    .venv/bin/python -c "
import json, pathlib
cur = json.loads(pathlib.Path('data/curriculum_2022.json').read_text(encoding='utf-8'))
rt_path = pathlib.Path('exam_db/ncic_standards.json')
rt_path.parent.mkdir(parents=True, exist_ok=True)
rt = json.loads(rt_path.read_text(encoding='utf-8')) if rt_path.exists() else {'version': '2022-33', 'categories': {}}
rt_cats = rt.setdefault('categories', {})
for k, v in (cur.get('categories') or {}).items():
    stds = v.get('standards') or []
    if stds:
        rt_cats[k] = stds
rt_path.write_text(json.dumps(rt, ensure_ascii=False, indent=2), encoding='utf-8')
" || true
    git checkout -- data/curriculum_2022.json
fi

if ! git pull --ff-only origin main; then
    echo "❌ git pull --ff-only 실패 (로컬 변경/충돌 확인 필요)"
    rm -f "$UPDATE_PENDING_FILE"
    exit 1
fi

if echo "$CHANGED_FILES" | grep -qx "requirements.txt"; then
    echo "📦 requirements.txt 변경 감지 → 패키지 업데이트 중..."
    .venv/bin/pip install -r requirements.txt
fi

echo "🔄 mogigosa.service 재시작 중..."
sudo systemctl restart mogigosa.service
rm -f "$UPDATE_PENDING_FILE"
.venv/bin/python scripts/wake_streamlit.py || true
echo "✅ 자동 업데이트 및 재시작 완료 (${REMOTE_HASH:0:7})"
