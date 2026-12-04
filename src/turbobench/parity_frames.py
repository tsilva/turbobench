"""Write visual evidence for exact native-frame mismatches."""

from __future__ import annotations

from base64 import b64decode
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from turbobench.util import sha256_bytes


def frame_mismatches(
    left: dict[str, Any], right: dict[str, Any]
) -> list[tuple[int, int, str, str]]:
    left_steps = [left["initial"], *left["steps"]]
    right_steps = [right["initial"], *right["steps"]]
    return [
        (step, lane, expected, actual)
        for step, (a, b) in enumerate(zip(left_steps, right_steps, strict=False))
        for lane, (expected, actual) in enumerate(
            zip(a["raw_frame_sha256"], b["raw_frame_sha256"], strict=False)
        )
        if expected != actual
    ]


def _read_frame(trace: dict[str, Any], step: int, lane: int, digest: str) -> np.ndarray:
    record = trace["frame_captures"][str(step)][lane]
    data = b64decode(record["rgb"], validate=True)
    if sha256_bytes(data) != digest:
        raise ValueError(f"replayed frame differs from parity trace at step {step}, lane {lane}")
    return np.frombuffer(data, dtype=np.uint8).reshape(record["shape"])


def write_frame_comparison(
    directory: Path,
    mismatch: tuple[int, int, str, str],
    authority: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    step, lane, expected, actual = mismatch
    left = _read_frame(authority, step, lane, expected)
    right = _read_frame(candidate, step, lane, actual)
    left_image, right_image = Image.fromarray(left), Image.fromarray(right)
    width = max(left_image.width, right_image.width)
    height = max(left_image.height, right_image.height)
    panel = Image.new("RGB", (3 * width + 24, height + 52), "#101820")
    draw = ImageDraw.Draw(panel)
    draw.text((6, 6), f"Parity mismatch at step {step}, lane {lane}", fill="white")
    for column, label, frame in (
        (0, "Pinned authority", left_image),
        (1, "Candidate", right_image),
    ):
        x = 6 + column * (width + 6)
        draw.text((x, 27), label, fill="white")
        panel.paste(frame, (x, 46))
    changed = None
    if left.shape == right.shape:
        mask = np.any(left != right, axis=2)
        changed = int(mask.sum())
        overlay = (right // 3).copy()
        overlay[mask] = (255, 54, 100)
        draw.text((2 * width + 18, 27), f"{changed} differing pixels", fill="white")
        panel.paste(Image.fromarray(overlay), (2 * width + 18, 46))
    else:
        draw.text((2 * width + 18, 27), "Different frame sizes", fill="white")
    path = directory / f"step-{step:06d}-lane-{lane}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)
    return {"step": step, "lane": lane, "changed_pixels": changed, "file": path.name}
