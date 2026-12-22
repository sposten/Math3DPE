"""A small software rasterizer: clip space in, pixels out. Used by Project Gofer.

What a GPU does with a triangle, written out in NumPy: near-plane clipping, the
perspective divide, back-face culling, edge functions, a z-buffer and
perspective-correct interpolation.
"""
import struct
import zlib

import numpy as np


class Framebuffer:
    def __init__(self, width, height, background=(1.0, 1.0, 1.0)):
        self.w, self.h = width, height
        self.color = np.tile(np.asarray(background, dtype=float), (height, width, 1))
        self.depth = np.ones((height, width))              # 1 = the far plane
        self.ids = np.full((height, width), -1, dtype=int) # which object owns each pixel


def clip_near(verts):
    """Sutherland-Hodgman against the near plane (clip z >= 0).

    verts: list of (clip position (4,), attributes (A,)) forming a convex polygon."""
    out = []
    for i, (p, a) in enumerate(verts):
        q, b = verts[(i + 1) % len(verts)]
        if p[2] >= 0:
            out.append((p, a))
        if (p[2] >= 0) != (q[2] >= 0):                     # this edge crosses the plane
            t = p[2] / (p[2] - q[2])
            out.append((p + t * (q - p), a + t * (b - a)))
    return out


def draw_triangle(fb, clip, attrs, shade, obj_id=0, cull=True, correct=True):
    """clip: (3, 4) clip-space corners, CCW from the front. attrs: (3, A) per-corner data.

    shade(attrs (N, A)) -> (N, 3) linear colors. correct=False uses the naive
    screen-space interpolation, to show why it is wrong."""
    poly = clip_near([(clip[i], attrs[i]) for i in range(3)])
    for k in range(1, len(poly) - 1):                      # a clipped triangle may be a quad
        _fill(fb, [poly[0], poly[k], poly[k + 1]], shade, obj_id, cull, correct)


def _fill(fb, tri, shade, obj_id, cull, correct):
    P = np.array([p for p, _ in tri])
    A = np.array([a for _, a in tri], dtype=float)
    inv_w = 1 / P[:, 3]
    ndc = P[:, :3] * inv_w[:, None]
    x = (ndc[:, 0] + 1) / 2 * fb.w
    y = (1 - ndc[:, 1]) / 2 * fb.h
    # Twice the signed area. Pixel y points down, so a CCW triangle comes out negative.
    area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
    if area == 0 or (cull and area > 0):
        return
    x0, x1 = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())), fb.w)
    y0, y1 = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())), fb.h)
    if x0 >= x1 or y0 >= y1:
        return
    px, py = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    w = np.empty((3,) + px.shape)
    for i in range(3):                                     # edge functions -> weights
        j, k = (i + 1) % 3, (i + 2) % 3
        w[i] = ((x[k] - x[j]) * (py - y[j]) - (px - x[j]) * (y[k] - y[j])) / area
    z = np.tensordot(ndc[:, 2], w, 1)                      # depth IS linear on screen
    window = (slice(y0, y1), slice(x0, x1))
    keep = (w >= 0).all(0) & (z >= 0) & (z < fb.depth[window])
    if not keep.any():
        return
    ws = w[:, keep]                                        # (3, N)
    if correct:
        ws = ws * inv_w[:, None]                           # weight by 1/w ...
        ws = ws / ws.sum(0)                                # ... then renormalize
    fb.depth[window][keep] = z[keep]
    fb.color[window][keep] = shade(ws.T @ A)
    fb.ids[window][keep] = obj_id


def to_srgb8(img):
    c = np.clip(img, 0, 1)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)


def downsample(img, k):
    """Average k x k blocks: render big, shrink, and jagged edges go away."""
    h, w = img.shape[0] // k, img.shape[1] // k
    return img[:h * k, :w * k].reshape(h, k, w, k, -1).mean((1, 3))


def write_png(path, rgb8):
    """Minimal PNG writer, so the project needs nothing but NumPy."""
    h, w, _ = rgb8.shape
    raw = np.hstack([np.zeros((h, 1), np.uint8), rgb8.reshape(h, w * 3)]).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
