"""Make training pictures for a YOLO sign detector from the user's own signs and films of the real car.

python scripts/make_sign_dataset.py --signs my_signs --films runs/live_*/original.mp4 --count 3000 --out datasets/signs
yolo detect train model=yolo26n.pt data=datasets/signs/data.yaml imgsz=960 epochs=60 fliplr=0    (on the computer with the GPU)

Without --signs the drawn signs of the simulator are used. Whole films go either to training or to validation,
so the score is measured in a room the network has not seen. A test on pictures of the real signs is still needed.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autonomous_rc.behavior.sign_set import drawn_sign_set, load_sign_set  # noqa: E402
from autonomous_rc.perception.sign_pictures import paste_signs, yolo_line  # noqa: E402


def film_pictures(path: str, count: int) -> list[np.ndarray]:
    """Evenly spread pictures of one film."""
    film = cv2.VideoCapture(path)
    total = int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in np.unique(np.linspace(0, max(0, total - 1), min(count, max(1, total))).astype(int)):
        film.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, image = film.read()
        if ok:
            out.append(image)
    film.release()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signs", type=Path, help="folder with signs.yaml; default: the drawn signs")
    p.add_argument("--films", nargs="+", required=True, help="films of the car's camera; patterns are allowed")
    p.add_argument("--out", type=Path, required=True, help="a new folder")
    p.add_argument("--count", type=int, default=3000)
    p.add_argument("--per-film", type=int, default=40, help="different backgrounds taken from each film")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"{args.out} is not empty")
    signs = load_sign_set(args.signs) if args.signs else drawn_sign_set()
    films = sorted({f for pattern in args.films for f in (glob.glob(pattern) or [pattern])})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(films)
    held_back = max(1, len(films) // 5) if len(films) > 1 else 0
    parts = {"val": films[:held_back], "train": films[held_back:]}
    made = {}
    for part, names in parts.items():
        backgrounds = [image for name in names for image in film_pictures(name, args.per_film)]
        if not backgrounds:
            if part == "train":
                p.error("no pictures could be read from the films")
            print("Only one film: there is no validation part. Use at least two films.")
            continue
        for kind in ("images", "labels"):
            (args.out / kind / part).mkdir(parents=True, exist_ok=True)
        count = round(args.count * (0.15 if part == "val" else 0.85))
        for n in range(count):
            # Every tenth picture stays without signs, so that the network also learns what is none.
            many = 0 if n % 10 == 0 else int(rng.integers(1, 4))
            image, labels = paste_signs(backgrounds[int(rng.integers(len(backgrounds)))], signs, rng, count=many)
            h, w = image.shape[:2]
            cv2.imwrite(str(args.out / "images" / part / f"{n:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (args.out / "labels" / part / f"{n:05d}.txt").write_text("\n".join(yolo_line(b, w, h) for b in labels), encoding="utf-8")
        made[part] = count
    data = {"path": str(args.out.resolve()), "train": "images/train", "val": "images/val" if "val" in made else "images/train", "names": {k: s.name for k, s in enumerate(signs)}}
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{made} pictures with {len(signs)} kinds of signs in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
