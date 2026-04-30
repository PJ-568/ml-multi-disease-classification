"""Run the full ML pipeline with logging and progress output."""

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

from src.events.bus import PipelineEventBus
from src.models.schemas import DoneEvent, ErrorEvent, ProgressEvent, StageEvent
from src.pipeline.runner import run_pipeline


async def main():
    # Clean previous artifacts
    removed: list[str] = []
    for f in ARTIFACTS_DIR.glob("*.joblib"):
        f.unlink()
        removed.append(f.name)
    flow_file = ARTIFACTS_DIR / "flow_record.json"
    if flow_file.exists():
        flow_file.unlink()
        removed.append("flow_record.json")
    if removed:
        print(f"🧹 已清理 {len(removed)} 个旧文件：{', '.join(removed)}\n")
    else:
        print("📂 无需清理\n")

    bus = PipelineEventBus()

    # Subscribe to get real-time events
    sub_id = bus.subscribe()
    queue = bus.get_queue(sub_id)
    assert queue is not None, "Subscription failed"

    # Run pipeline in background
    task = asyncio.create_task(run_pipeline(bus))

    # Monitor events
    last_print = 0.0
    while not task.done():
        try:
            event = await asyncio.wait_for(queue.get(), timeout=5.0)
            now = time.time()
            if isinstance(event, StageEvent):
                print(f"\n=== Stage: {event.stage_name} ===")
                last_print = now
            elif isinstance(event, DoneEvent):
                print(
                    f"\n=== DONE: best_model={event.best_model}, "
                    f"metrics={event.metrics} ==="
                )
            elif isinstance(event, ProgressEvent):
                if now - last_print > 2.0:
                    print(f"  {event.model}: {event.status}")
                    last_print = now
        except asyncio.TimeoutError:
            pass  # just continue

    # Check for errors
    try:
        await task
    except Exception as e:
        print(f"\n### ERROR: {e}")

    # Dump final flow record
    flow_path = Path("artifacts/flow_record.json")
    if flow_path.exists():
        record = json.loads(flow_path.read_text(encoding="utf-8"))
        print("\n=== FLOW RECORD ===")
        print(json.dumps(record, ensure_ascii=False, indent=2))
    else:
        print("\n❌ flow_record.json was not created")

    # List saved models
    print("\n=== SAVED MODELS ===")
    for f in sorted(Path("artifacts").glob("*.joblib")):
        size_mb = f.stat().st_size / 1024 / 1024
        print(f"  {f.name}: {size_mb:.1f} MB")


if __name__ == "__main__":
    asyncio.run(main())
