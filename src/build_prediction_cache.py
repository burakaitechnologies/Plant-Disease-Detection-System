from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app import (
    EXAMPLE_CACHE_PATH,
    EXAMPLE_DIR,
    MODEL_ID,
    image_fingerprint,
    normalize_image,
    score_image,
)


def main() -> None:
    examples = sorted(
        [
            *EXAMPLE_DIR.glob("*.jpg"),
            *EXAMPLE_DIR.glob("*.jpeg"),
            *EXAMPLE_DIR.glob("*.png"),
            *EXAMPLE_DIR.glob("*.webp"),
        ]
    )
    cache: dict[str, object] = {"model_id": MODEL_ID, "examples": {}}

    for path in examples:
        image = normalize_image(Image.open(path))
        rows, note = score_image(image)
        fingerprint = image_fingerprint(image)
        cache["examples"][fingerprint] = {
            "source_file": str(Path("data") / "examples" / path.name),
            "rows": rows,
            "live_note": note,
        }
        print(f"{path.name}: {rows[0][1]} ({rows[0][2]})")

    EXAMPLE_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote {EXAMPLE_CACHE_PATH}")


if __name__ == "__main__":
    main()
