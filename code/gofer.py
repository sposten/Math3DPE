#!/usr/bin/env python3
"""Project Gofer: a robot arm that goes for whatever you click.

    uv run --no-project --with numpy python code/gofer.py                 # one still + a pick report
    uv run --no-project --with numpy python code/gofer.py --frames 48     # a whole animation as PNGs

Everything is built from pe3d.py (math) and raster.py (pixels).
"""
import argparse
import time
from pathlib import Path

import numpy as np

import pe3d as m
from raster import Framebuffer, downsample, draw_triangle, to_srgb8, write_png

BLUE, ORANGE = (0.018, 0.12, 0.78), (0.82, 0.12, 0.008)     # linear-light colors
STEEL, INK = (0.45, 0.48, 0.53), (0.03, 0.04, 0.06)
BASE_H, UPPER, FORE, HAND = 0.5, 1.0, 0.9, 0.4              # arm sizes, meters


# ---------------------------------------------------------------- meshes
class Mesh:
    """Triangle soup: positions (T, 3, 3), unit normals (T, 3, 3), uvs (T, 3, 2)."""

    def __init__(self, tris, normals, uvs):
        self.tris, self.normals, self.uvs = (np.array(a, dtype=float) for a in (tris, normals, uvs))

    def volume(self):
        """Signed volume: positive when every face winds counterclockwise from outside."""
        a, b, c = self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]
        return float(np.sum(a * np.cross(b, c)) / 6)


def box(lo, hi):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    tris, normals, uvs = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3)
            n[axis] = sign
            u = np.roll(n, 1) * sign                        # n, u, v form a right-handed set
            v = np.cross(n, u)
            quad = [c + h * (n + su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            quv = [(0, 0), (1, 0), (1, 1), (0, 1)]
            for i, j, k in ((0, 1, 2), (0, 2, 3)):
                tris.append([quad[i], quad[j], quad[k]])
                normals.append([n, n, n])
                uvs.append([quv[i], quv[j], quv[k]])
    return Mesh(tris, normals, uvs)


def cylinder(radius, y0, y1, sides=24):
    """Along +Y, with smooth side normals and flat caps."""
    tris, normals, uvs = [], [], []
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.column_stack([np.sin(ang), np.zeros(sides + 1), np.cos(ang)])
    lo, hi, up = m.vec(0, y0, 0), m.vec(0, y1, 0), m.vec(0, 1, 0)
    for i in range(sides):
        n0, n1, u0, u1 = ring[i], ring[i + 1], i / sides, (i + 1) / sides
        a, b, c, d = lo + radius * n0, lo + radius * n1, hi + radius * n1, hi + radius * n0
        tris += [[a, b, c], [a, c, d], [hi, d, c], [lo, b, a]]
        normals += [[n0, n1, n1], [n0, n1, n0], [up] * 3, [-up] * 3]
        uvs += [[(u0, 0), (u1, 0), (u1, 1)], [(u0, 0), (u1, 1), (u0, 1)], [(0, 0)] * 3, [(0, 0)] * 3]
    return Mesh(tris, normals, uvs)


# ---------------------------------------------------------------- scene graph
class Node:
    """A named transform with a parent. Meshes hang off nodes."""

    def __init__(self, name, parent=None, t=(0, 0, 0), q=m.QUAT_IDENTITY, s=1.0,
                 mesh=None, color=STEEL, pattern="plain", pickable=False):
        self.name, self.parent = name, parent
        self.t, self.q, self.s = np.array(t, dtype=float), np.array(q, dtype=float), s
        self.mesh, self.color, self.pattern, self.pickable = mesh, color, pattern, pickable

    def parent_from_local(self):
        return m.trs(self.t, self.q, self.s)

    def world_from_local(self):
        M = self.parent_from_local()
        return M if self.parent is None else self.parent.world_from_local() @ M

    def reparent(self, new_parent):
        """Change parents without moving in the world (rigid transforms only)."""
        local = self.world_from_local()
        if new_parent is not None:
            local = m.rigid_inverse(new_parent.world_from_local()) @ local
        self.parent = new_parent
        self.t, self.q = local[:3, 3].copy(), m.quat_from_matrix(local[:3, :3])


class Scene:
    def __init__(self):
        N = Node
        self.table = N("table", mesh=box((-2.4, -0.12, -1.6), (2.4, 0, 2.2)), color=(0.62, 0.62, 0.6), pattern="checker")
        self.base = N("base", mesh=cylinder(0.32, 0, 0.18), color=INK)
        self.turret = N("turret", self.base, mesh=cylinder(0.2, 0.18, BASE_H), color=STEEL)
        self.shoulder = N("shoulder", self.turret, t=(0, BASE_H, 0))
        self.elbow = N("elbow", self.shoulder, t=(0, UPPER, 0))
        self.wrist = N("wrist", self.elbow, t=(0, FORE, 0))
        parts = [
            N("upper arm", self.shoulder, mesh=box((-0.09, 0.0, -0.09), (0.09, UPPER, 0.09)), color=ORANGE),
            N("forearm", self.elbow, mesh=box((-0.07, 0.0, -0.07), (0.07, FORE, 0.07)), color=(0.75, 0.76, 0.78)),
            N("palm", self.wrist, mesh=box((-0.2, 0.08, -0.07), (0.2, 0.16, 0.07)), color=INK),
            N("finger L", self.wrist, mesh=box((-0.2, 0.16, -0.05), (-0.155, HAND + 0.08, 0.05)), color=INK),
            N("finger R", self.wrist, mesh=box((0.155, 0.16, -0.05), (0.2, HAND + 0.08, 0.05)), color=INK),
        ]
        for joint, r in ((self.shoulder, 0.15), (self.elbow, 0.125), (self.wrist, 0.1)):
            knuckle = N(joint.name + " joint", joint, q=m.quat((0, 0, 1), np.pi / 2),
                        mesh=cylinder(r, -0.15, 0.15), color=STEEL)
            parts.append(knuckle)
        self.blocks = [
            N("blue striped block", t=(-1.25, 0.15, 0.75), q=m.quat((0, 1, 0), 0.5), mesh=box((-0.15,) * 3, (0.15,) * 3),
              color=BLUE, pattern="stripes", pickable=True),
            N("orange block", t=(1.2, 0.15, 0.95), q=m.quat((0, 1, 0), -0.3), mesh=box((-0.15,) * 3, (0.15,) * 3),
              color=ORANGE, pickable=True),
            N("gray can", t=(0.1, 0.15, 1.45), mesh=cylinder(0.15, -0.15, 0.15), color=STEEL, pickable=True),
        ]
        self.nodes = [self.table, self.base, self.turret] + parts + self.blocks

    # ------------------------------------------------ posing the arm
    def pose(self):
        return [self.turret.q.copy(), self.shoulder.q.copy(), self.elbow.q.copy(), self.wrist.q.copy()]

    def set_pose(self, qs):
        self.turret.q, self.shoulder.q, self.elbow.q, self.wrist.q = (np.array(q) for q in qs)

    def fingertip(self):
        return m.transform_point(self.wrist.world_from_local(), m.vec(0, HAND, 0))


def quarter_turn(a):
    """The same angle modulo 90 degrees, in [-45, 45): a square block looks the same."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def solve_reach(tip, block_yaw=0.0):
    """Joint rotations that put the grip point at `tip`, hand pointing straight down,
    fingers lined up with a square block turned by block_yaw."""
    wrist = np.asarray(tip, dtype=float) + m.vec(0, HAND, 0)
    yaw = np.arctan2(wrist[0], wrist[2])
    turret = m.quat((0, 1, 0), yaw)
    # Work in the turret's frame, where the whole arm lives in the plane x = 0.
    goal = m.quat_rotate(m.quat_conj(turret), wrist - m.vec(0, BASE_H, 0))
    guess = [m.vec(0, 0, 0), m.vec(0, UPPER, 0.3), m.vec(0, UPPER, 0.3 + FORE)]       # elbow up
    guess[1] = UPPER * m.normalize(guess[1])
    guess[2] = guess[1] + m.vec(0, 0, FORE)
    joints, _ = m.fabrik(guess, goal, tol=1e-6, max_iter=200)
    up, fore = joints[1] - joints[0], joints[2] - joints[1]
    a1 = np.arctan2(up[2], up[1])                    # R_x(a) carries +Y toward +Z
    a2 = np.arctan2(fore[2], fore[1])
    X = (1, 0, 0)
    spin = m.quat((0, 1, 0), quarter_turn(yaw - block_yaw))
    return [turret, m.quat(X, a1), m.quat(X, a2 - a1), m.quat_mul(m.quat(X, np.pi - a2), spin)]


DROP = m.vec(-0.75, 0.15, 1.35)
REST = [m.quat((0, 1, 0), 0.0), m.quat((1, 0, 0), -0.35), m.quat((1, 0, 0), 1.5), m.quat((1, 0, 0), 1.2)]


def smoothstep(t):
    return t * t * (3 - 2 * t)


def blend_pose(a, b, t):
    return [m.slerp(qa, qb, smoothstep(t)) for qa, qb in zip(a, b)]


def pick_and_place(scene, block, drop, frames_per_move=8):
    """Yields once per frame while the arm carries block to the drop point."""
    W = block.world_from_local()
    grab, yaw = W[:3, 3], m.matrix_to_euler_yxz(W[:3, :3])[0]
    lift = m.vec(0, 0.55, 0)
    keys = [solve_reach(grab + lift, yaw), solve_reach(grab, yaw), solve_reach(grab + lift, yaw),
            solve_reach(drop + lift), solve_reach(drop), solve_reach(drop + lift), REST]
    at = scene.pose()
    for i, key in enumerate(keys):
        for f in range(1, frames_per_move + 1):
            scene.set_pose(blend_pose(at, key, f / frames_per_move))
            yield
        at = key
        if i == 1:
            block.reparent(scene.wrist)              # grip
        if i == 4:
            block.reparent(None)                     # release


# ---------------------------------------------------------------- camera, picking, rendering
class Camera:
    def __init__(self, eye=(2.6, 2.7, 4.6), target=(0, 0.75, 0.35), fovy=np.radians(38), near=0.1, far=50.0):
        self.world_from_camera = m.look_at_pose(eye, target)
        self.fovy, self.near, self.far = fovy, near, far

    def clip_from_world(self, aspect):
        return m.perspective(self.fovy, aspect, self.near, self.far) @ m.rigid_inverse(self.world_from_camera)


def pick(scene, camera, px, py, width, height):
    """The nearest node under a pixel, as (node, distance, world hit point)."""
    o, d = m.pixel_ray(px, py, width, height, camera.fovy, camera.world_from_camera)
    best = (None, np.inf, None)
    for node in scene.nodes:
        if node.mesh is None:
            continue
        W = node.world_from_local()
        pts = np.einsum("ab,tvb->tva", W[:3, :3], node.mesh.tris) + W[:3, 3]
        flat = pts.reshape(-1, 3)
        if m.ray_box(o, d, flat.min(0), flat.max(0)) is None:       # cheap reject
            continue
        for a, b, c in pts:
            hit = m.ray_triangle(o, d, a, b, c, cull=True)
            if hit and hit[0] < best[1]:
                best = (node, hit[0], o + hit[0] * d)
    return best


LIGHT = m.normalize([0.45, 1.0, 0.55])


def make_shader(node):
    base = np.array(node.color)

    def shade(a):                                    # a: normal xyz, uv
        n = a[:, :3] / np.linalg.norm(a[:, :3], axis=1, keepdims=True)
        albedo = np.tile(base, (len(a), 1))
        if node.pattern == "checker":
            odd = (n[:, 1] > 0.5) & ((np.floor(a[:, 3] * 10) + np.floor(a[:, 4] * 12)) % 2 == 1)
            albedo[odd] *= 0.62
        if node.pattern == "stripes":
            albedo[(a[:, 3] * 4) % 1 > 0.5] = (0.8, 0.85, 0.95)
        return albedo * (0.28 + 0.85 * np.clip(n @ LIGHT, 0, 1))[:, None]
    return shade


def render(scene, camera, width=640, height=400, samples=2):
    fb = Framebuffer(width * samples, height * samples, background=(0.86, 0.89, 0.93))
    clip_from_world = camera.clip_from_world(width / height)
    planes = m.frustum_planes(clip_from_world)
    drawn = 0
    for i, node in enumerate(scene.nodes):
        W = node.world_from_local()
        pts = np.einsum("ab,tvb->tva", W[:3, :3], node.mesh.tris) + W[:3, 3]
        flat = pts.reshape(-1, 3)
        if not m.box_in_frustum(planes, flat.min(0), flat.max(0)):
            continue
        normals = node.mesh.normals @ m.normal_matrix(W).T
        clip = np.concatenate([pts, np.ones(pts.shape[:2] + (1,))], axis=2) @ clip_from_world.T
        attrs = np.concatenate([normals, node.mesh.uvs], axis=2)
        shade = make_shader(node)
        for t in range(len(pts)):
            draw_triangle(fb, clip[t], attrs[t], shade, obj_id=i)
        drawn += len(pts)
    return fb, drawn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=0, help="render this many animation frames (0 = one still)")
    ap.add_argument("--click", type=float, nargs=2, default=(412, 325), metavar=("PX", "PY"))
    ap.add_argument("--out", default="gofer_out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    W, H = 640, 400
    scene, camera = Scene(), Camera()
    scene.set_pose(REST)
    start = time.perf_counter()
    fb, drawn = render(scene, camera, W, H)
    print(f"rendered {drawn} triangles at {W}x{H} (2x2 samples) in {time.perf_counter() - start:.2f} s")
    write_png(out / "still.png", to_srgb8(downsample(fb.color, 2)))
    node, dist, point = pick(scene, camera, *args.click, W, H)
    print("clicked:", node.name if node else "nothing", f"at {dist:.3f} m," if node else "", "point", np.round(point, 3) if node else "")
    if node is None or not node.pickable or args.frames == 0:
        return
    steps = max(1, round(args.frames / 7))
    for i, _ in enumerate(pick_and_place(scene, node, DROP, steps)):
        fb, _ = render(scene, camera, W, H)
        write_png(out / f"frame_{i:03d}.png", to_srgb8(downsample(fb.color, 2)))
    print("block now at", np.round(node.world_from_local()[:3, 3], 4), "->", out)


if __name__ == "__main__":
    main()
