"""Quick CLI smoke test: run the inference engine directly on image files."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import inference  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "test-output"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inference.start_loading()

    for raw in args.images:
        path = Path(raw)
        started = time.perf_counter()
        try:
            result = inference.analyze_image_bytes(path.read_bytes())
        except Exception as exc:  # noqa: BLE001
            print(f"[{path.name}] ERROR {type(exc).__name__}: {exc}")
            continue
        elapsed = time.perf_counter() - started
        annotated = result.pop("annotated_image", None)
        if annotated:
            img_bytes = base64.b64decode(annotated.split(",", 1)[1])
            (out_dir / f"{path.stem}-annotated.jpg").write_bytes(img_bytes)
        print(f"[{path.name}] {elapsed:.2f}s -> {json.dumps(result, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
