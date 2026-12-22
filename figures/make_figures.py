#!/usr/bin/env python3
"""Rebuild every figure in "The Pro Enough Guide to 3D Math & Transformations".

Run from the repo root:
  uv run --no-project --with numpy --with matplotlib python figures/make_figures.py

The math comes from code/pe3d.py; the checkerboards, buffers and arm frames are pixels from code/raster.py.
Every distinction is carried by a label, line style or shape as well as by color.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import gofer  # noqa: E402
import pe3d as m  # noqa: E402
from raster import Framebuffer, downsample, draw_triangle, to_srgb8  # noqa: E402

BLUE, ORANGE, INK, GRAY, PALE = "#2563eb", "#ea580c", "#0f172a", "#64748b", "#cbd5e1"
plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "pe3d", "font.family": "Arial", "font.size": 11,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200,
})


def save(fig, name, **kw):
    fig.savefig(HERE / f"{name}.svg", format="svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.06, **kw)
    plt.close(fig)
    print("wrote", name)


def arrow(ax, a, b, color=INK, ls="-", lw=2.0, head=14):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                                    mutation_scale=head, shrinkA=0, shrinkB=0))


def bare(ax, lim):
    ax.set_xlim(*lim[:2])
    ax.set_ylim(*lim[2:])
    ax.set_aspect("equal")
    ax.axis("off")


def viewer(eye, target=(0, 0, 0), k=3.0):
    """A gentle perspective for 3D sketches: returns world point -> 2D."""
    V = m.look_at(eye, target)
    d = m.length(np.asarray(eye, float) - np.asarray(target, float))

    def f(p):
        q = m.transform_point(V, np.asarray(p, float))
        return np.array([q[0], q[1]]) * (d / -q[2])
    return f


# ----------------------------------------------------------------
def fig_handedness():
    R, U, B = m.vec(1, 0, 0), m.vec(0, 1, 0), m.vec(0, 0, 1)     # right, up, toward the reader
    panels = [("Right-handed, Y up", "this guide, glTF, Godot", R, U, B),
              ("Left-handed, Y up", "Unity, classic Direct3D", R, U, -B),
              ("Right-handed, Z up", "Blender", R, -B, U),
              ("Left-handed, Z up", "Unreal Engine", -B, R, U)]
    f = viewer((2.6, 2.2, 5.0))
    fig, axes = plt.subplots(1, 4, figsize=(8.2, 2.75))
    for ax, (title, who, X, Y, Z) in zip(axes, panels):
        for s in np.linspace(-0.9, 0.9, 5):                       # the floor
            for a, b in (((s, 0, -0.9), (s, 0, 0.9)), ((-0.9, 0, s), (0.9, 0, s))):
                ax.plot(*np.array([f(a), f(b)]).T, color=PALE, lw=0.8, zorder=0)
        for v, name, c, ls in ((X, "X", ORANGE, "-"), (Y, "Y", BLUE, "-"), (Z, "Z", INK, "--")):
            arrow(ax, f((0, 0, 0)), f(1.12 * v), c, ls)
            p = f(1.38 * v)
            ax.text(*p, name, color=c, fontsize=14, fontweight="bold", ha="center", va="center")
        bare(ax, (-1.35, 1.6, -1.05, 1.75))
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=4)
        ax.text(0.12, -1.0, who, ha="center", fontsize=9.5, color=GRAY)
    fig.tight_layout(w_pad=0.4)
    save(fig, "handedness")


# ----------------------------------------------------------------
def fig_normals():
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    t = np.linspace(0, np.pi, 200)
    S = np.diag([2.0, 0.7])
    a = np.radians([25, 55, 90, 125, 155])
    N = np.column_stack([np.cos(a), np.sin(a)])
    titles = ["Before: a circle", "Normals multiplied by M\n(wrong: they lean)", "Normals multiplied by the\ninverse transpose (right)"]
    for ax, M, NM, title, c, ls in zip(axes, (np.eye(2), S, S), (np.eye(2), S, np.linalg.inv(S).T), titles,
                                       (INK, ORANGE, BLUE), ("-", "--", "-")):
        ax.plot(*(M @ [np.cos(t), np.sin(t)]), color=INK)
        for n in N:
            p, d = M @ n, NM @ n
            tan = M @ np.array([-n[1], n[0]])
            tan = tan / np.linalg.norm(tan) * 0.28
            ax.plot(*np.array([p - tan, p + tan]).T, color=GRAY, lw=1.2)
            arrow(ax, p, p + 0.62 * d / np.linalg.norm(d), c, ls, 1.8, 11)
        bare(ax, (-2.75, 2.75, -0.2, 1.85))
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    save(fig, "normals")


# ----------------------------------------------------------------
def fig_pivot():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    door = np.array([[2, 0], [3.2, 0], [3.2, 0.25], [2, 0.25], [2, 0]]).T
    for ax, pivot, title in zip(axes, (np.zeros(2), np.array([2, 0.0])),
                                ("Rotate about the world origin:\nthe door flies off", "Rotate about the hinge:\nthe door opens")):
        for i, deg in enumerate((0, 35, 70)):
            R = m.rot_z(np.radians(deg))[:2, :2]
            P = R @ (door - pivot[:, None]) + pivot[:, None]
            ax.fill(*P, facecolor=("white", "#dbeafe", "#93c5fd")[i], edgecolor=(GRAY, BLUE, BLUE)[i], lw=1.6)
            c = P[:, :4].mean(1) + R @ [0.92, 0.0]
            ax.text(*c, f"{deg}°", ha="center", va="center", fontsize=10)
        ax.plot(0, 0, "+", color=INK, ms=11, mew=2)
        ax.text(-0.05, -0.38, "origin", ha="center", fontsize=9.5)
        if pivot[0]:
            ax.plot(*pivot, "o", mfc="white", mec=ORANGE, ms=9, mew=2.2)
            ax.text(2.0, -0.42, "hinge (pivot)", color=ORANGE, ha="center", fontsize=9.5)
        bare(ax, (-0.6, 4.1, -0.65, 3.9))
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    save(fig, "pivot")


# ----------------------------------------------------------------
def fig_projection():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.3), gridspec_kw=dict(width_ratios=[1.45, 1]))
    n, f, half = 1.0, 5.0, np.radians(25)
    k = np.tan(half)
    a.fill([-n, -f, -f, -n], [n * k, f * k, -f * k, -n * k], color="#dbeafe", lw=0)
    for s in (1, -1):
        a.plot([0, -f], [0, s * f * k], color=GRAY, lw=1)
    a.plot([-n, -n], [-n * k, n * k], color=BLUE)
    a.plot([-f, -f], [-f * k, f * k], color=BLUE, ls="--")
    a.text(-n, -n * k - 0.38, "near", ha="center", color=BLUE)
    a.text(-f, -f * k - 0.38, "far", ha="center", color=BLUE)
    P = np.array([-3.6, 1.15])
    a.plot([0, P[0]], [0, P[1]], color=ORANGE, lw=1.6)
    a.plot(*P, "o", color=ORANGE)
    a.plot([P[0]] * 2, [0, P[1]], color=ORANGE, ls=":", lw=1.4)
    a.plot([-6, 0.5], [0, 0], color=INK, lw=0.8)
    a.text(P[0] - 0.12, P[1] + 0.2, "P", color=ORANGE, ha="center")
    a.text(P[0] - 0.12, 0.45, "y", color=ORANGE, ha="right")
    a.text(-2.75, -0.36, "distance = −z", ha="center", fontsize=10)
    ys = P[1] / -P[0]
    a.plot(-1, ys, "s", color=INK, ms=6)
    a.text(-0.93, ys + 0.42, "y / −z", ha="left", fontsize=10)
    a.plot(0, 0, "o", mfc="white", mec=INK, ms=8)
    a.text(0.1, -0.38, "eye", ha="left")
    bare(a, (-5.7, 0.9, -2.9, 2.6))
    a.set_title("Camera space: similar triangles", fontsize=10.5)
    b.add_patch(plt.Rectangle((0, -1), 1.6, 2, fc="#dbeafe", ec="none"))
    b.plot([0, 0], [-1, 1], color=BLUE)
    b.plot([1.6, 1.6], [-1, 1], color=BLUE, ls="--")
    M = m.perspective(2 * half, 1, n, f)
    lines = [1.5, 2, 3, 4]
    for d in lines:
        c = M @ [0, 0, -d, 1]
        b.plot([1.6 * c[2] / c[3]] * 2, [-1, 1], color=GRAY, lw=1)
        b.text(1.6 * c[2] / c[3], 1.06, f"{d:g}", ha="center", fontsize=9, color=GRAY)
        a.plot([-d, -d], [-d * k, d * k], color=GRAY, lw=1)
    c = M @ [0, P[1], P[0], 1]
    b.plot(1.6 * c[2] / c[3], c[1] / c[3], "o", color=ORANGE)
    b.text(1.6 * c[2] / c[3] - 0.08, c[1] / c[3] + 0.09, "P", color=ORANGE, ha="right")
    b.text(0, -1.24, "depth 0", ha="center", color=BLUE)
    b.text(1.6, -1.24, "depth 1", ha="center", color=BLUE)
    b.text(-0.12, 0.93, "y = 1", ha="right", fontsize=10)
    b.text(-0.12, -1.0, "y = −1", ha="right", fontsize=10)
    b.text(0.8, 1.3, "distances from the eye", ha="center", fontsize=9, color=GRAY)
    bare(b, (-0.75, 1.95, -1.4, 1.5))
    b.set_title("After the divide: a box", fontsize=10.5)
    fig.tight_layout()
    save(fig, "projection")


# ----------------------------------------------------------------
def fig_perspective_correct():
    def shade(a):
        odd = (np.floor(a[:, 0] * 8) + np.floor(a[:, 1] * 8)) % 2 == 1
        return np.where(odd[:, None], (0.02, 0.13, 0.75), (0.85, 0.88, 0.95))
    quad = np.array([[-1.6, -0.9, -1.4, 1], [1.6, -0.9, -1.4, 1], [1.6, -0.9, -9, 1], [-1.6, -0.9, -9, 1]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    P = m.perspective(np.radians(58), 1.5, 0.1, 100)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, ok, title in zip(axes, (False, True), ("Interpolating u, v directly (wrong)", "Interpolating u/w, v/w, 1/w (right)")):
        fb = Framebuffer(1080, 720)
        for tri in ((0, 1, 2), (0, 2, 3)):
            draw_triangle(fb, quad[list(tri)] @ P.T, uv[list(tri)], shade, correct=ok)
        img = to_srgb8(downsample(fb.color, 2))
        ax.imshow(img[170:], interpolation="nearest")
        ax.axis("off")
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    save(fig, "perspective_correct")


# ----------------------------------------------------------------
def depth_resolution(dist, near, far, mode):
    """World-space gap between neighboring representable depth values at a distance."""
    if mode == "unorm24":
        dz = 1 / (2 ** 24 - 1)
        return dz * dist ** 2 * (far - near) / (near * far)
    if mode == "float":
        z = (far / (far - near)) * (1 - near / dist)
        return np.spacing(z.astype(np.float32)).astype(float) * dist ** 2 * (far - near) / (near * far)
    z = near / dist                                              # reversed, infinite far
    return np.spacing(z.astype(np.float32)).astype(float) * dist ** 2 / near


def fig_depth():
    d = np.logspace(-0.99, 3.999, 1200)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for mode, c, ls in (("float", ORANGE, "-"), ("unorm24", INK, "--"), ("reversed", BLUE, "-")):
        y = depth_resolution(d, 0.1, 1e4, mode)
        ax.loglog(d, y, color=c, ls=ls, lw=2)
    ax.text(55, 1.5e-1, "standard Z: 32-bit float (solid)\nand 24-bit integer (dashed)\nland on the same line", ha="right", fontsize=10.5)
    ax.text(500, 3e-7, "reversed-Z,\n32-bit float", color=BLUE, ha="left")
    ax.axhline(1e-3, color=INK, lw=0.8, ls=":")
    ax.text(0.11, 1.7e-3, "1 millimeter", fontsize=9.5)
    ax.set_xlabel("distance from the camera (m)")
    ax.set_ylabel("smallest gap the buffer\ncan tell apart (m)")
    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(1e-10, 1e3)
    fig.tight_layout()
    save(fig, "depth")


# ----------------------------------------------------------------
def fig_gimbal():
    f = viewer((2.4, 1.6, 4.2))
    a = np.linspace(0, 2 * np.pi, 160)
    circ = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    for ax, pitch, title in zip(axes, (np.radians(25), np.pi / 2),
                                ("Pitch 25°: three different axes", "Pitch 90°: yaw and roll share an axis")):
        Rx = m.rot_x(pitch)
        # ring planes: the yaw ring turns about Y, pitch about X, roll about the pitched Z
        for basis, r, c, ls, lw in ((m.rot_x(np.pi / 2), 1.0, INK, "--", 1.6),
                                    (m.rot_y(np.pi / 2), 0.84, GRAY, "-", 1.6),
                                    (Rx, 0.68, BLUE, "-", 2.0)):
            pts = np.array([f(p) for p in r * circ @ basis.T])
            ax.plot(*pts.T, color=c, ls=ls, lw=lw)
        for v, r, c, ls, name in ((m.vec(0, 1, 0), 1.35, INK, "--", "yaw axis"), (m.vec(1, 0, 0), 1.3, GRAY, "-", "pitch axis"),
                                  (Rx @ m.vec(0, 0, 1), 1.35, BLUE, "-", "roll axis")):
            arrow(ax, f(0 * v), f(r * v), c, ls, 2.0)
            p = f(r * v)
            if name == "yaw axis":
                ax.text(p[0] + 0.1, p[1] + 0.03, name, color=c, ha="left")
            elif name == "pitch axis":
                ax.text(p[0] + 0.02, p[1] - 0.2, name, color=c, ha="center")
            elif pitch < 1:
                ax.text(p[0] - 0.1, p[1] - 0.2, name, color=c, ha="center")
            else:
                ax.text(p[0] - 0.12, p[1] - 0.12, "roll axis\n(now −Y)", color=c, ha="right")
        bare(ax, (-1.6, 1.85, -1.65, 1.55))
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    save(fig, "gimbal_lock")


# ----------------------------------------------------------------
def fig_slerp():
    A, B = m.QUAT_IDENTITY, m.quat((0, 0, 1), np.radians(160))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ts = np.linspace(0, 1, 9)
    th = np.linspace(0, np.radians(80), 100)
    a.plot(np.cos(th), np.sin(th), color=PALE, lw=6, solid_capstyle="round")
    qa, qb = np.array([1, 0]), np.array([np.cos(np.radians(80)), np.sin(np.radians(80))])
    a.plot(*np.array([qa, qb]).T, color=ORANGE, ls="--", lw=1.4)
    for t in ts:
        c = (1 - t) * qa + t * qb
        n = c / np.linalg.norm(c)
        a.plot([0.0, n[0] * 1.0], [0.0, n[1] * 1.0], color=ORANGE, lw=0.5)
        a.plot(*c, "s", color=ORANGE, ms=4)
        a.plot(*(n * 1.0), "s", mfc="white", mec=ORANGE, ms=6, mew=1.5)
        s = np.array([np.cos(t * th[-1]), np.sin(t * th[-1])])
        a.plot(*(s * 1.1), "o", color=BLUE, ms=6)
    a.text(1.14, 0.0, "a", va="top", ha="left", fontsize=13)
    a.text(qb[0] * 1.2, qb[1] * 1.2, "b", ha="center", fontsize=13)
    a.text(0.98, 0.82, "● slerp: even steps", color=BLUE, fontsize=10)
    a.text(0.0, -0.17, "□ nlerp: bunched at the ends", color=ORANGE, fontsize=10)
    bare(a, (-0.1, 1.75, -0.22, 1.32))
    t = np.linspace(0, 1, 201)

    def angle(fn):
        return np.array([2 * np.degrees(np.arctan2(q[3], q[0])) for q in (fn(A, B, x) for x in t)])
    b.plot(t, np.gradient(angle(m.slerp), t), color=BLUE)
    b.plot(t, np.gradient(angle(m.nlerp), t), color=ORANGE, ls="--")
    b.text(0.03, 168, "slerp", color=BLUE)
    b.text(0.5, 200, "nlerp", color=ORANGE, ha="center")
    b.set_ylim(0, 215)
    b.set_xlim(0, 1)
    b.set_xlabel("t")
    b.set_ylabel("turning speed (° per unit t)")
    fig.tight_layout()
    save(fig, "slerp")


# ----------------------------------------------------------------
def fig_skinning():
    ys = np.linspace(-1.5, 1.5, 25)
    ang = np.linspace(0, 2 * np.pi, 13)
    ring = np.column_stack([np.cos(ang), 0 * ang, np.sin(ang)]) * 0.38
    pts = np.array([[r + [0, y, 0] for r in ring] for y in ys]).reshape(-1, 3)
    w1 = np.clip((pts[:, 1] + 0.5), 0, 1)
    W = np.column_stack([1 - w1, w1])
    f = viewer((0.8, 1.6, 6.0))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3))
    twist = np.array([np.eye(4), m.linear(m.rot_y(np.radians(170)))])
    for ax, P, title, c in zip(axes, (pts, m.skin_linear(pts, W, twist), m.skin_dual_quat(pts, W, twist)),
                               ("At rest", "Linear blend, 170° twist:\nthe waist collapses", "Dual quaternion, 170° twist:\nradius kept"),
                               (GRAY, ORANGE, BLUE)):
        G = np.array([f(p) for p in P]).reshape(len(ys), len(ang), 2)
        for row in G:
            ax.plot(*row.T, color=c, lw=0.9)
        for col in range(len(ang)):
            ax.plot(*G[:, col].T, color=c, lw=0.9)
        bare(ax, (-0.95, 0.95, -1.75, 1.75))
        ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    save(fig, "skinning")


# ----------------------------------------------------------------
def fig_curves():
    P = np.array([[0, 0], [1, 2.1], [2.6, 2.0], [3.2, 0.2], [4.8, 0.5], [5.6, 2.2]], float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
    t = np.linspace(0, 1, 60)
    a.plot(*P.T, "o", color=INK, ms=7)
    a.plot(*P.T, color=PALE, lw=1, zorder=0)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    cr = np.concatenate([[m.catmull_rom(*Q[i:i + 4], x) for x in t] for i in range(len(Q) - 3)])
    bs = np.concatenate([[m.bspline(*P[i:i + 4], x) for x in t] for i in range(len(P) - 3)])
    bz = np.array([m.bezier(P[:4], x) for x in t])
    a.plot(*cr.T, color=BLUE)
    a.plot(*bs.T, color=ORANGE, ls="--")
    a.plot(*bz.T, color=GRAY, ls=":", lw=2.4)
    a.text(1.8, 2.5, "Catmull–Rom", color=BLUE, ha="center")
    a.text(3.75, 1.25, "B-spline", color=ORANGE)
    a.text(1.3, 0.72, "Bézier (first\nfour points)", color=GRAY, ha="left", fontsize=10)
    bare(a, (-0.3, 6.0, -0.35, 2.85))
    a.set_title("Same control points, three curves", fontsize=10.5)
    s = np.linspace(0, 1, 49)

    def curve(u):
        return np.array([2.2 * u, 0.9 * np.sin(2 * np.pi * u) * (1 - 0.2 * u), 0.55 * np.cos(2 * np.pi * u)])
    pts = np.array([curve(u) for u in s])
    tan = np.array([m.normalize(curve(u + 1e-4) - curve(u - 1e-4)) for u in s])
    acc = np.array([(curve(u + 1e-3) - 2 * curve(u) + curve(u - 1e-3)) / 1e-6 for u in s])
    fre = np.array([m.normalize(k - (k @ T) * T) for k, T in zip(acc, tan)])
    rmf = m.rotation_minimizing_frames(pts, tan, fre[0])
    f = viewer((1.4, 2.3, 5), (1.1, 0, 0))
    for off, N, c, ls, label in ((1.0, fre, ORANGE, "--", "Frenet: swaps sides with each bend"), (-1.05, rmf, BLUE, "-", "Rotation-minimizing: no extra twist")):
        C = np.array([f(p) for p in pts]) + [0, off]
        b.plot(*C.T, color=INK, lw=1.8)
        for i in range(0, len(s), 2):
            q = f(pts[i] + 0.36 * N[i]) + [0, off]
            b.plot(*np.array([C[i], q]).T, color=c, lw=1.2)
            b.plot(*q, "s" if ls == "--" else "o", color=c, ms=2.6)
        b.text(1.1 - 1.1, off + 0.98, label, color=c, ha="center", fontsize=10)
    bare(b, (-1.6, 1.6, -2.1, 2.2))
    fig.tight_layout()
    save(fig, "curves")


# ----------------------------------------------------------------
def fig_fabrik():
    start = np.array([[0, 0, 0], [0.35, 0.95, 0], [1.05, 1.65, 0], [1.95, 1.9, 0]], float)
    target = m.vec(2.05, 0.45, 0)
    L = np.linalg.norm(np.diff(start, axis=0), axis=1)
    back = start.copy()
    back[-1] = target
    for i in (2, 1, 0):
        back[i] = back[i + 1] + L[i] * m.normalize(back[i] - back[i + 1])
    one, _ = m.fabrik(start, target, max_iter=1)
    done, it = m.fabrik(start, target, tol=1e-3)
    print("  fabrik iterations for the figure:", it)
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.6))
    for ax, P, title, c in zip(axes, (start, back, one, done),
                               ("Start", "Backward pass:\ntip on target, root adrift", "Forward pass:\nroot pinned again", f"After {it} rounds:\nwithin 1 mm"),
                               (GRAY, ORANGE, ORANGE, BLUE)):
        if P is not start:
            ax.plot(*start[:, :2].T, color=PALE, lw=1.5, marker="o", ms=4)
        ax.plot(*P[:, :2].T, color=c, lw=3, marker="o", ms=7, mfc="white", mew=2, ls="--" if c == ORANGE else "-")
        ax.plot(*target[:2], "x", color=INK, ms=10, mew=2.5)
        ax.plot(0, 0, "^", color=INK, ms=9, zorder=0)
        bare(ax, (-0.45, 2.45, -0.35, 2.15))
        ax.set_title(title, fontsize=10)
    axes[0].text(2.05, 0.13, "target", ha="center", fontsize=9.5)
    axes[0].text(0.15, -0.2, "root", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fabrik")


# ----------------------------------------------------------------
def fig_buffers():
    scene, cam = gofer.Scene(), gofer.Camera()
    scene.set_pose(gofer.REST)
    W, H = 640, 400
    fb, _ = gofer.render(scene, cam, W, H, samples=2)
    depth = fb.depth[::2, ::2]
    near, far = cam.near, cam.far
    dist = near * far / (far - depth * (far - near))
    dist[fb.ids[::2, ::2] < 0] = np.nan
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.35), layout="constrained")
    axes[0].imshow(to_srgb8(downsample(fb.color, 2)))
    px, py = 412, 325
    node, d, _ = gofer.pick(scene, cam, px, py, W, H)
    axes[0].plot(px, py, "+", color="white", ms=15, mew=4)
    axes[0].plot(px, py, "+", color=INK, ms=13, mew=2)
    axes[0].annotate(f"click → {node.name},\n{d:.2f} m away", (px + 12, py), (395, 105), fontsize=10,
                     arrowprops=dict(arrowstyle="-|>", color=INK), ha="left")
    im = axes[1].imshow(dist, cmap="cividis_r")
    for ax in axes:
        ax.axis("off")
        ax.set_xlim(0, 640)
        ax.set_ylim(400, 40)
    axes[0].set_title("Color buffer, and a ray-cast pick", fontsize=10.5)
    axes[1].set_title("Depth buffer, converted to meters", fontsize=10.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, aspect=14)
    cb.set_label("distance (m)", fontsize=10)
    save(fig, "buffers")


def fig_frames():
    scene, cam = gofer.Scene(), gofer.Camera(eye=(2.5, 2.5, 4.4), target=(0, 0.62, 0.45), fovy=np.radians(34))
    scene.set_pose(gofer.REST)
    keep = {8: "1. Hover", 16: "2. Grip", 24: "3. Lift", 28: "4. Swing (slerp)", 40: "5. Place", 56: "6. Rest"}
    shots = []
    for i, _ in enumerate(gofer.pick_and_place(scene, scene.blocks[1], gofer.DROP, 8), 1):
        if i in keep:
            fb, _ = gofer.render(scene, cam, 480, 330, samples=2)
            shots.append((keep[i], to_srgb8(downsample(fb.color, 2))))
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 4.25))
    for ax, (title, img) in zip(axes.flat, shots):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5, pad=3)
    fig.tight_layout(w_pad=0.5, h_pad=1.6)
    save(fig, "gofer_frames")


if __name__ == "__main__":
    for fn in (fig_handedness, fig_normals, fig_pivot, fig_projection, fig_perspective_correct, fig_depth, fig_gimbal,
               fig_slerp, fig_skinning, fig_curves, fig_fabrik, fig_buffers, fig_frames):
        fn()
