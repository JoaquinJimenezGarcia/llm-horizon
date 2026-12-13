#!/usr/bin/env python3
"""Generate Horizon macOS app + menu-bar icons (PNG + .icns)."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "packaging" / "macos" / "icons"
STATUS_DIR = ROOT / "src" / "horizon" / "macos" / "resources"


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path: Path, rgba: list[tuple[int, int, int, int]], size: int) -> None:
    """Write a square RGBA PNG without third-party deps."""
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # filter none
        for x in range(size):
            r, g, b, a = rgba[y * size + x]
            raw.extend((r, g, b, a))
    compressed = zlib.compress(bytes(raw), 9)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _blend(bg: tuple[int, int, int], fg: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    fr, fg_, fb, fa = fg
    if fa >= 255:
        return fr, fg_, fb, 255
    if fa <= 0:
        return (*bg, 0)
    a = fa / 255.0
    r = int(bg[0] * (1 - a) + fr * a)
    g = int(bg[1] * (1 - a) + fg_ * a)
    b = int(bg[2] * (1 - a) + fb * a)
    return r, g, b, 255


def paint_icon(size: int, *, template: bool = False) -> list[tuple[int, int, int, int]]:
    """
    Clean product mark: deep slate disc, warm sand horizon line, soft amber sun arc.
    Avoids purple-glow AI clichés.
    """
    pixels: list[tuple[int, int, int, int]] = []
    cx = cy = (size - 1) / 2.0
    radius = size * 0.46
    horizon_y = size * 0.58
    line_w = max(1.5, size * 0.045)
    arc_r = size * 0.22
    arc_w = max(1.5, size * 0.04)

    slate = (28, 42, 56)
    sand = (214, 186, 140)
    amber = (212, 146, 74)

    for y in range(size):
        for x in range(size):
            dx = x - cx
            dy = y - cy
            dist = math.hypot(dx, dy)

            if template:
                # Template images: black glyphs + alpha. Strokes stay bold at 16–18pt
                # menu-bar size (thin 64→18 downscales used to look "missing").
                alpha = 0
                bold_line = max(line_w * 1.75, size * 0.09)
                bold_arc = max(arc_w * 1.75, size * 0.08)
                if dist <= radius * 0.95:
                    if abs(y - horizon_y) <= bold_line / 2 and abs(dx) <= radius * 0.78:
                        alpha = 255
                    ad = math.hypot(dx, y - horizon_y)
                    if (
                        horizon_y - arc_r - bold_arc <= y <= horizon_y + bold_line / 2
                        and abs(ad - arc_r) <= bold_arc / 2
                        and abs(dx) <= arc_r + bold_arc
                    ):
                        alpha = 255
                pixels.append((0, 0, 0, alpha))
                continue

            if dist > radius:
                pixels.append((0, 0, 0, 0))
                continue

            # Soft edge
            edge = max(0.0, min(1.0, (radius - dist) / max(1.0, size * 0.03)))
            base_a = int(255 * edge)

            # Vertical wash: slightly lighter above the horizon
            t = y / max(1, size - 1)
            bg = (
                int(slate[0] + (10 if t < 0.55 else -6)),
                int(slate[1] + (14 if t < 0.55 else -4)),
                int(slate[2] + (18 if t < 0.55 else -2)),
            )

            color = (*bg, base_a)

            # Horizon line
            if abs(y - horizon_y) <= line_w / 2 and abs(dx) <= radius * 0.72:
                color = _blend(bg, (*sand, int(230 * edge)))

            # Sun arc above horizon
            ad = math.hypot(dx, y - horizon_y)
            if y <= horizon_y and abs(ad - arc_r) <= arc_w / 2 and abs(dx) <= arc_r + arc_w:
                color = _blend(color[:3], (*amber, int(240 * edge)))

            pixels.append(color)
    return pixels


def build_icns(png_paths: dict[int, Path], icns_path: Path) -> None:
    """
    Write a modern .icns by embedding PNG payloads.

    Icon type codes (PNG-compressed) documented by Apple / community tools.
    """
    # OSType → pixel size
    icns_types = {
        b"icp4": 16,
        b"icp5": 32,
        b"icp6": 64,
        b"ic07": 128,
        b"ic08": 256,
        b"ic09": 512,
        b"ic10": 1024,
        b"ic11": 32,   # 16@2x
        b"ic12": 64,   # 32@2x
        b"ic13": 256,  # 128@2x
        b"ic14": 512,  # 256@2x
    }

    parts: list[bytes] = []
    for ostype, size in icns_types.items():
        src = png_paths.get(size)
        if src is None or not src.is_file():
            continue
        data = src.read_bytes()
        parts.append(ostype + struct.pack(">I", len(data) + 8) + data)

    if not parts:
        raise RuntimeError("no PNG sizes available for .icns")

    body = b"".join(parts)
    blob = b"icns" + struct.pack(">I", len(body) + 8) + body
    icns_path.parent.mkdir(parents=True, exist_ok=True)
    icns_path.write_bytes(blob)

    # Also keep a large PNG for tooling that prefers it.
    largest = max(png_paths)
    icns_path.with_suffix(".png").write_bytes(png_paths[largest].read_bytes())


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_DIR.mkdir(parents=True, exist_ok=True)

    sizes = (16, 32, 64, 128, 256, 512, 1024)
    png_paths: dict[int, Path] = {}
    for size in sizes:
        path = OUT_DIR / f"horizon-{size}.png"
        write_png(path, paint_icon(size, template=False), size)
        png_paths[size] = path
        print(f"wrote {path}")

    status = STATUS_DIR / "StatusItem.png"
    write_png(status, paint_icon(64, template=True), 64)
    print(f"wrote {status}")

    icns = OUT_DIR / "AppIcon.icns"
    build_icns(png_paths, icns)
    if icns.is_file():
        print(f"wrote {icns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
