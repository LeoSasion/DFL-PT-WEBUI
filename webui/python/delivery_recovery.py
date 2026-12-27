"""Fixed WebUI entry for previewing and recovering one interrupted export."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"))
    from core.video_delivery import review_delivery

    if len(sys.argv) not in (2, 4):
        raise ValueError("Expected workspace or workspace with confirmed id and revision")
    print(json.dumps(review_delivery(*sys.argv[1:])))
