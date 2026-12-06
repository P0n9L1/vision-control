"""V4L2 camera discovery and reliable low-latency capture opening."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import cv2


_VIDEO_NODE_RE = re.compile(r"^video(\d+)$")


def list_v4l2_cameras(sysfs_root: Path = Path("/sys/class/video4linux")) -> list[tuple[int, str]]:
    """Return sorted (device_index, device_name) pairs from Linux sysfs."""
    if not sysfs_root.exists():
        return []

    found: list[tuple[int, str]] = []
    for entry in sysfs_root.iterdir():
        match = _VIDEO_NODE_RE.match(entry.name)
        if not match:
            continue
        idx = int(match.group(1))
        name_file = entry / "name"
        try:
            name = name_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            name = f"video{idx}"
        found.append((idx, name))

    found.sort(key=lambda item: item[0])
    return found


def list_cameras(max_probe: int = 5) -> list[tuple[int, str]]:
    """List available cameras across Linux (V4L2 sysfs) and Windows (DirectShow probe)."""
    if sys.platform.startswith("linux"):
        return list_v4l2_cameras()
    if sys.platform == "win32":
        cams: list[tuple[int, str]] = []
        consecutive_misses = 0
        for idx in range(max_probe):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened() and idx == 0 and not cams:
                cap.release()
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cams.append((idx, f"Camera {idx}"))
                cap.release()
                consecutive_misses = 0
            else:
                cap.release()
                consecutive_misses += 1
                if (cams and consecutive_misses >= 1) or consecutive_misses >= 2:
                    break
        return cams
    return []


def resolve_camera_index(
    selector: str | int | None,
    cameras: list[tuple[int, str]] | None = None,
) -> tuple[int, str]:
    """Resolve a camera selector ('auto', '0', or 'Logitech') into (index, name)."""
    cams = list_cameras() if cameras is None else sorted(cameras, key=lambda c: c[0])
    cam_map = dict(cams)

    if isinstance(selector, int):
        return selector, cam_map.get(selector, f"camera{selector}")

    raw = (selector or "auto").strip()
    if raw.isdigit():
        idx = int(raw)
        return idx, cam_map.get(idx, f"camera{idx}")

    if raw.lower() == "auto":
        for idx, name in cams:
            if "general webcam" in name.lower():
                return idx, name
        if cams:
            return cams[0]
        return 0, "camera0"

    needle = raw.lower()
    for idx, name in cams:
        if needle in name.lower():
            return idx, name

    raise ValueError(
        f"No camera matching {selector!r}. Available: "
        + (", ".join(f"[{i}] {n}" for i, n in cams) or "none")
    )


def _configure_capture(
    cap: cv2.VideoCapture,
    width: int,
    height: int,
    fps: int,
    use_mjpg: bool,
) -> None:
    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera(
    index: int,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
) -> cv2.VideoCapture:
    """Open webcam reliably (trying requested 1080p MJPG, default, 720p, then 640x480 fallback)."""
    if sys.platform.startswith("linux"):
        api = cv2.CAP_V4L2
    elif sys.platform == "win32":
        api = cv2.CAP_DSHOW
    else:
        api = cv2.CAP_ANY
    attempts = [
        (width, height, True),
        (width, height, False),
    ]
    if (width, height) != (1280, 720):
        attempts.append((1280, 720, True))
    attempts.extend([
        (640, 480, True),
        (640, 480, False),
    ])

    for req_w, req_h, use_mjpg in attempts:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue

        _configure_capture(cap, req_w, req_h, fps, use_mjpg=use_mjpg)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        cap.release()

    dev_desc = f"/dev/video{index}" if sys.platform.startswith("linux") else f"camera #{index}"
    raise RuntimeError(
        f"Cannot open or read frames from webcam ({dev_desc}). "
        "Try another index or check if another application holds the device."
    )
