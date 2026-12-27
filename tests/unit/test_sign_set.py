"""User sign sets and the training pictures made from them."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from autonomous_rc.behavior import Meaning
from autonomous_rc.behavior.sign_set import drawn_sign_set, load_sign_set
from autonomous_rc.perception.sign_pictures import paste_signs, yolo_line


def _folder(tmp_path: Path, listing: str) -> Path:
    picture = np.full((120, 100, 3), 250, np.uint8)
    cv2.circle(picture, (50, 60), 40, (20, 20, 200), -1)
    folder = tmp_path / "שלטים"  # names in Hebrew must work on Windows
    folder.mkdir()
    cv2.imencode(".png", picture)[1].tofile(folder / "round.png")
    (folder / "signs.yaml").write_text(listing, encoding="utf-8")
    return folder


def test_own_pictures_get_meanings(tmp_path: Path) -> None:
    signs = load_sign_set(_folder(tmp_path, "signs:\n  - {name: my_stop, meaning: stop, picture: round.png, width_cm: 3}\n  - {name: slow, meaning: speed_limit, value: 20, picture: round.png}\n"))
    assert [(s.name, s.meaning, s.value) for s in signs] == [("my_stop", Meaning.STOP, None), ("slow", Meaning.SPEED_LIMIT, 20.0)]
    assert signs[0].width_m == pytest.approx(0.03)
    alpha = signs[0].picture[:, :, 3]
    assert abs(alpha.shape[0] - 81) <= 2 and alpha[0, 0] == 0 and alpha[40, 40] == 255  # the white background is gone


@pytest.mark.parametrize(("entry", "message"), [
    ("{name: a, meaning: dance, picture: round.png}", "meaning must be"),
    ("{name: a, meaning: speed_limit, picture: round.png}", "needs a value"),
    ("{name: a, meaning: stop, picture: none.png}", "cannot read"),
    ("{name: a, meaning: stop, picture: round.png, width_cm: 400}", "width_cm"),
    ("{meaning: stop, picture: round.png}", "name of its own"),
])
def test_mistakes_are_explained(tmp_path: Path, entry: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_sign_set(_folder(tmp_path, f"signs:\n  - {entry}\n"))


def test_training_pictures_have_boxes_around_the_signs() -> None:
    signs, rng = drawn_sign_set(), np.random.default_rng(3)
    background = np.full((360, 640, 3), 128, np.uint8)
    found = 0
    for _ in range(12):
        image, labels = paste_signs(background, signs, rng, count=2)
        assert image.shape == background.shape
        for label in labels:
            x1, y1, x2, y2 = (int(v) for v in label.box)
            assert np.abs(image[y1:y2, x1:x2].astype(int) - 128).max() > 40
            numbers = [float(v) for v in yolo_line(label, 640, 360).split()]
            assert numbers[0] == label.sign and all(0.0 <= v <= 1.0 for v in numbers[1:])
            found += 1
    assert found >= 10
    assert (background == 128).all()
