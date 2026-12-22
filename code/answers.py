"""Numbers behind Appendix D. Run: uv run --no-project --with numpy python code/answers.py"""
import numpy as np

import gofer
import pe3d as m

np.set_printoptions(precision=4, suppress=True)
rad, deg, v = np.radians, np.degrees, m.vec


def show(label, *values):
    print(f"{label:6}", *values)


# Phone (section 1): facing us, screen normal +Z, top +Y. "Away" = top goes to -Z; clockwise from above = -Y turn.
tip, turn = m.rot_x(rad(-90)), m.rot_y(rad(-90))
for name, R in (("1ab tip then turn", turn @ tip), ("1ab turn then tip", tip @ turn)):
    show(name, "top ->", R @ v(0, 1, 0), "screen ->", R @ v(0, 0, 1))
show("2b", m.rot_y(rad(90)) @ v(0, 0, 1))
n = np.cross(v(2, 0, 0), v(0, 0, -2)); show("3", n, m.length(n) / 2)
C = np.array([[0, 1, 0], [0, 0, 1], [-1, 0, 0]], float)
show("4", np.linalg.det(C), C @ v(300, 100, 50) / 100)
nn = m.normalize(v(.6, .8 / 3, 0))
show("5", nn, m.transform_normal(m.linear(np.diag([1., 3, 1])), v(.6, .8, 0)),
     "steepness before/after", deg(np.arccos(.8)), deg(np.arccos(nn[1])))
show("7", m.trs([0, 3, -2], m.quat((0, 1, 0), rad(180)), .5))
P = m.about_pivot(m.linear(np.eye(3) * 3), v(1, 0, 0)); show("8a", m.transform_point(P, v(2, 0, 0)))
W = m.trs([10, 0, 0], m.quat((0, 1, 0), rad(90)))
show("9", m.transform_point(W, v(.5, .6, -2)), m.transform_point(m.rigid_inverse(W), v(5, 0, 0)))
show("10a", m.look_at((0, 0, 5), (0, 0, 0)))
V = m.look_at((5, 0, 0), (0, 0, 0)); show("10b", V, m.transform_point(V, v(0, 0, -1)))
p = m.perspective(rad(90), 1, .1, 100) @ np.array([2, 1, -4, 1.]); show("11a", p[:3] / p[3])
show("11b", deg(2 * np.arctan(16 / 9 * np.tan(rad(30)))))
near, far = .1, 100.
A, B = near / (far - near), near * far / (far - near)
show("11c", (A * -near + B) / near, (A * -far + B) / far, m.perspective_reversed(rad(60), 1, near, far)[2])
show("12a", (m.perspective(rad(60), 16 / 9, .1, 100) @ np.array([0, 1, 5, 1.])))
show("13a", (1 / 6 * .5) / (.5 / 2 + .5 / 6)); s = np.linspace(0, 1, 100001)
def step(n, f, d): return (f - n) * d * d / (f * n)            # meters per unit of depth
show("14a", step(.01, 1000, 50) / step(.1, 1000, 50), step(.01, 1000, 50) / step(.01, 200, 50))
show("15a", m.rot_axis(v(0, 0, 1), rad(90)) @ v(1, 0, 0)); show("15c", m.rot_axis(m.normalize(v(1, 1, 0)), np.pi))
Rx, Rz = m.rot_x(rad(90)), m.rot_z(rad(90)); show("16a", Rx @ Rz @ v(1, 0, 0), Rz @ Rx @ v(1, 0, 0))
show("16b", np.allclose(m.euler_yxz_to_matrix(0, np.pi, 0), m.euler_yxz_to_matrix(np.pi, 0, np.pi)))
show("17a", m.quat((1, 0, 0), rad(60))); show("17b", m.quat_to_axis_angle(np.array([3 ** .5 / 2, 0, -.5, 0])), deg(rad(60)))
h = .5 ** .5; show("17c", m.quat_mul(np.array([h, 0, h, 0]), np.array([h, 0, h, 0])))
show("18a", m.quat_to_axis_angle(np.array([-h, 0, 0, -h])))
show("18b", m.quat_to_axis_angle(np.array([h, 0, h, 0])), m.quat_to_axis_angle(np.array([0, h, 0, h])))
show("18c", deg(2 * np.arccos(.966)))
q = m.slerp(m.QUAT_IDENTITY, m.quat((0, 1, 0), rad(90)), 1 / 3); show("19a", q, deg(2 * np.arccos(q[0])))
show("19b", m.quat_rotate(m.slerp(m.quat((0, 1, 0), rad(350)), m.quat((0, 1, 0), rad(10)), .5), v(0, 0, 1)))
a60, a30 = 1 - np.exp(-5 / 60), 1 - np.exp(-5 / 30); show("19c", a60, a30, 1 - (1 - a60) ** 2)
M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (0, 3, 0), (-3, 0, 0), (0, 0, 3), (7, 0, 0)
show("20a", *m.decompose_trs(M)); show("20b", *m.decompose_trs(np.diag([1., 1, -1, 1])))
w = 300 / 60 * 2 * np.pi; show("21", w, w * .3, deg(w / 60))
I, L = v(1, 2, 3), v(.01, .01, 18); q = m.QUAT_IDENTITY; low = 1.0
def omega(q): return m.quat_rotate(q, m.quat_rotate(m.quat_conj(q), L) / I)
for _ in range(8000):
    mid = m.integrate_orientation(q, omega(q), 5e-4); q = m.integrate_orientation(q, omega(mid), 1e-3)
    low = min(low, m.quat_rotate(q, v(0, 0, 1))[2])
show("21c", "smallest Z of the body Z axis:", low)
show("22a", m.vec(0, 1, 0) @ v(9, -1, 4) - 2); show("22b", m.ray_plane(v(0, 5, 0), v(0, 1, 0), v(0, 1, 0), 0))
show("22c", m.length(v(2, .4, 0) - m.closest_on_segment(v(2, .4, 0), v(0, 0, 0), v(4, 0, 0))))
show("23a", m.ray_sphere(v(0, 0, 10), v(0, 0, -1), v(0, 3, 0), 1), 10 ** 2 - (109 - 1))
box = (v(-1, -1, -1), v(1, 1, 1))
show("23bc", m.ray_box(v(-3, 0, 0), v(1, 1, 0), *box), m.ray_box(v(0, 0, 0), v(1, 0, 0), *box))
show("24b", .25 * 10 + .25 * 20 + .5 * 40); show("25a", .6 * 1 + .8 * 2)
uv = np.array([[0, 0], [-1, 0], [0, 1.]]); tri = np.array([[0, 0, 0], [2, 0, 0], [0, 0, -2.]])
show("26", (np.array([-.6, 0, .8]) + 1) / 2, m.triangle_tangent(tri, uv))
S = m.trs([0, 1, 0], m.quat((0, 0, 1), rad(90))) @ np.linalg.inv(m.translation([0, 1, 0]))
show("27", 2 * deg(np.arccos(.5)), m.transform_point(S, v(0, 2, 0)))
xs = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0], [9, 0, 0]], float); show("28b", (9 - 1) / 2, m.catmull_rom(*xs, .5))
show("29a", deg(np.arccos((1.3 ** 2 - 1 - .81) / 1.8)))
cyl = gofer.cylinder(1, 0, 1, 24); show("30a", len(cyl.tris))
b = gofer.box((0, 0, 0), (1, 2, 3))
vols = []
for i in range(12):
    c = gofer.box((0, 0, 0), (1, 2, 3)); c.tris[i] = c.tris[i][[0, 2, 1]]; vols.append(c.volume())
show("30b", sorted(set(np.round(vols, 4))))
sc = gofer.Scene(); sc.elbow.q = m.quat((1, 0, 0), rad(90)); show("31a", sc.fingertip())
sc.shoulder.q = sc.elbow.q; show("31b", sc.fingertip())
sc = gofer.Scene(); sc.shoulder.q = m.quat((1, 0, 0), rad(90)); sc.turret.q = m.quat((0, 1, 0), rad(90))
show("31c", sc.wrist.world_from_local())
show("32a", .3 / .4); show("33a", .28 + .85 * np.cos(rad(60)))
cam = gofer.Camera(); sc = gofer.Scene(); sc.set_pose(gofer.REST)
fb, _ = gofer.render(sc, cam, 320, 200, samples=1); rng = np.random.default_rng(0); ok = 0
for _ in range(600):
    x, y = rng.integers(0, 320), rng.integers(0, 200)
    got, *_ = gofer.pick(sc, cam, x, y, 320, 200)
    ok += got is (sc.nodes[fb.ids[y, x]] if fb.ids[y, x] >= 0 else None)
show("34b", ok); show("35a", np.sqrt(1.9 ** 2 - .05 ** 2))
sc.set_pose(gofer.solve_reach(v(3, .15, 0), 0)); show("35b", sc.fingertip())
A_, B_ = gofer.REST, gofer.solve_reach(v(1.2, .15, .95), -.3)
worst = max(2 * deg(np.arccos(min(1, abs(m.slerp(p, q, t) @ m.nlerp(p, q, t))))) for p, q in zip(A_, B_) for t in s[::5000])
show("35c", "worst slerp/nlerp gap, degrees:", worst)
f = np.float32; show("37", [d for d in (65536, 131072) ], [float(np.spacing(f(d))) for d in (65536, 131071, 131072)],
                     float(np.spacing(f(6371000))), f(16777216) + f(1))
r, d = m.dual_quat(np.eye(3), v(2, 4, 6)); show("38ab", r, d, m.quat_mul(r, d) + m.quat_mul(d, r))
def mirror(a): return np.array([[np.cos(2 * a), np.sin(2 * a)], [np.sin(2 * a), -np.cos(2 * a)]])
show("38c", mirror(rad(30)) @ mirror(0) @ [1, 0])
