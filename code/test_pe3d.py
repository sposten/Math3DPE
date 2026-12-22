#!/usr/bin/env python3
"""Tests for the math library, the rasterizer and Project Gofer.

    uv run --no-project --with numpy --with scipy python code/test_pe3d.py

SciPy is used only here, as an independent second opinion on rotations.
"""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import gofer
import pe3d as m
from raster import Framebuffer, draw_triangle

rng = np.random.default_rng(7)


def rand_quat():
    return m.normalize(rng.normal(size=4))


def scipy_rot(q):
    return Rotation.from_quat(q, scalar_first=True)


class Rotations(unittest.TestCase):
    def test_handedness(self):
        np.testing.assert_allclose(m.rot_x(np.pi / 2) @ [0, 1, 0], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(m.rot_y(np.pi / 2) @ [0, 0, 1], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(m.rot_z(np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_rodrigues_and_quaternion_match_scipy(self):
        for _ in range(200):
            axis, a = m.normalize(rng.normal(size=3)), rng.uniform(-6, 6)
            want = Rotation.from_rotvec(axis * a).as_matrix()
            np.testing.assert_allclose(m.rot_axis(axis, a), want, atol=1e-12)
            np.testing.assert_allclose(m.quat_to_matrix(m.quat(axis, a)), want, atol=1e-12)

    def test_product_rotate_and_double_cover(self):
        for _ in range(200):
            a, b, v = rand_quat(), rand_quat(), rng.normal(size=3)
            np.testing.assert_allclose(m.quat_to_matrix(m.quat_mul(a, b)),
                                       m.quat_to_matrix(a) @ m.quat_to_matrix(b), atol=1e-12)
            np.testing.assert_allclose(m.quat_rotate(a, v), scipy_rot(a).apply(v), atol=1e-12)
            np.testing.assert_allclose(m.quat_rotate(-a, v), m.quat_rotate(a, v), atol=1e-12)

    def test_matrix_round_trip_including_half_turns(self):
        qs = [rand_quat() for _ in range(300)]
        qs += [m.quat(ax, np.pi) for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0))]
        for q in qs:
            back = m.quat_from_matrix(m.quat_to_matrix(q))
            self.assertAlmostEqual(abs(back @ q), 1.0, places=12)

    def test_slerp_matches_scipy(self):
        for _ in range(100):
            a, b, t = rand_quat(), rand_quat(), rng.uniform()
            want = Slerp([0, 1], Rotation.concatenate([scipy_rot(a), scipy_rot(b)]))(t)
            self.assertAlmostEqual(abs(m.slerp(a, b, t) @ want.as_quat(scalar_first=True)), 1.0, places=6)

    def test_euler_round_trip_and_gimbal_lock(self):
        for _ in range(200):
            y, p, r = rng.uniform(-3, 3), rng.uniform(-1.5, 1.5), rng.uniform(-3, 3)
            R = m.euler_yxz_to_matrix(y, p, r)
            np.testing.assert_allclose(R, Rotation.from_euler("YXZ", [y, p, r]).as_matrix(), atol=1e-12)
            np.testing.assert_allclose(m.matrix_to_euler_yxz(R), [y, p, r], atol=1e-7)
        for pitch in (np.pi / 2, -np.pi / 2):
            R = m.euler_yxz_to_matrix(0.7, pitch, 0.4)
            np.testing.assert_allclose(m.euler_yxz_to_matrix(*m.matrix_to_euler_yxz(R)), R, atol=1e-7)

    def test_quat_between(self):
        for _ in range(100):
            u, v = m.normalize(rng.normal(size=3)), m.normalize(rng.normal(size=3))
            np.testing.assert_allclose(m.quat_rotate(m.quat_between(u, v), u), v, atol=1e-9)
        u = m.vec(1, 0, 0)
        np.testing.assert_allclose(m.quat_rotate(m.quat_between(u, -u), u), -u, atol=1e-9)

    def test_axis_angle_round_trip(self):
        for _ in range(100):
            q = rand_quat()
            self.assertAlmostEqual(abs(m.quat(*m.quat_to_axis_angle(q)) @ q), 1.0, places=12)


class Transforms(unittest.TestCase):
    def test_decompose(self):
        for _ in range(100):
            t, q = rng.normal(size=3), rand_quat()
            s = rng.uniform(0.2, 3, 3) * [rng.choice([-1, 1]), 1, 1]
            t2, R2, s2, shear = m.decompose_trs(m.trs(t, q, s))
            np.testing.assert_allclose(m.translation(t2) @ m.linear(R2) @ m.scaling(s2), m.trs(t, q, s), atol=1e-9)
            self.assertLess(shear, 1e-9)

    def test_shear_is_detected(self):
        parent = m.scaling((2, 1, 1))
        child = m.linear(m.rot_z(np.pi / 4))
        self.assertGreater(m.decompose_trs(parent @ child)[3], 0.5)

    def test_normals_stay_perpendicular(self):
        for _ in range(100):
            M = m.trs(rng.normal(size=3), rand_quat(), rng.uniform(0.2, 3, 3))
            n = m.normalize(rng.normal(size=3))
            tangent = np.cross(n, rng.normal(size=3))
            self.assertAlmostEqual(m.transform_normal(M, n) @ m.transform_vector(M, tangent), 0, places=9)

    def test_view_matrix(self):
        eye, target = m.vec(3, 2, 5), m.vec(0, 1, 0)
        V = m.look_at(eye, target)
        np.testing.assert_allclose(m.transform_point(V, eye), 0, atol=1e-12)
        np.testing.assert_allclose(m.transform_point(V, target), [0, 0, -m.length(eye - target)], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(V), 1)
        for up_or_down in (m.vec(0, 5, 0), m.vec(0, -5, 0)):
            self.assertAlmostEqual(np.linalg.det(m.look_at(up_or_down, (0, 0, 0))), 1)

    def test_projection_depth_ends(self):
        def z(P, d):
            c = P @ [0, 0, -d, 1]
            return c[2] / c[3]
        args = (1.0, 1.5, 0.1, 100.0)
        for make, near, far in ((m.perspective, 0, 1), (m.perspective_gl, -1, 1), (m.perspective_reversed, 1, 0)):
            self.assertAlmostEqual(z(make(*args), 0.1), near)
            self.assertAlmostEqual(z(make(*args), 100.0), far)
        self.assertAlmostEqual(z(m.perspective_reversed(1.0, 1.5, 0.1), 1e9), 0)

    def test_nearest_rotation(self):
        R = m.quat_to_matrix(rand_quat())
        for fix in (m.orthonormalize, m.nearest_rotation):
            F = fix(R + rng.normal(scale=1e-3, size=(3, 3)))
            np.testing.assert_allclose(F.T @ F, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(F), 1)
            np.testing.assert_allclose(F, R, atol=1e-2)


class Geometry(unittest.TestCase):
    def test_ray_triangle_against_plane_and_barycentrics(self):
        hits = 0
        for _ in range(500):
            a, b, c = rng.normal(size=(3, 3))
            o, d = rng.normal(size=3) * 4, m.normalize(rng.normal(size=3))
            d = m.normalize(-o + 0.5 * d)
            hit = m.ray_triangle(o, d, a, b, c)
            t = m.ray_plane(o, d, *m.plane_from_points(a, b, c))
            inside = t is not None and (m.barycentric(o + t * d, a, b, c) >= 0).all()
            self.assertEqual(hit is not None, inside)
            if hit:
                hits += 1
                self.assertAlmostEqual(hit[0], t, places=7)
                np.testing.assert_allclose((1 - hit[1] - hit[2]) * a + hit[1] * b + hit[2] * c, o + t * d, atol=1e-7)
        self.assertGreater(hits, 20)

    def test_ray_sphere_and_box(self):
        o = m.vec(0, 0, 5)
        self.assertAlmostEqual(m.ray_sphere(o, m.vec(0, 0, -1), m.vec(0, 0, 0), 1), 4)
        self.assertIsNone(m.ray_sphere(o, m.vec(0, 0, 1), m.vec(0, 0, 0), 1))
        self.assertAlmostEqual(m.ray_sphere(m.vec(0, 0, 0), m.vec(0, 0, 1), m.vec(0, 0, 0), 1), 1)
        lo, hi = m.vec(-1, -1, -1), m.vec(1, 1, 1)
        self.assertAlmostEqual(m.ray_box(o, m.vec(0, 0, -1), lo, hi), 4)
        self.assertEqual(m.ray_box(m.vec(0, 0, 0), m.vec(0, 0, -1), lo, hi), 0)
        self.assertIsNone(m.ray_box(m.vec(3, 0, 5), m.vec(0, 0, -1), lo, hi))

    def test_frustum(self):
        P = m.perspective(np.radians(60), 1.5, 0.5, 50) @ m.look_at((0, 0, 5), (0, 0, 0))
        planes = m.frustum_planes(P)
        for _ in range(500):
            p = rng.uniform(-40, 40, 3)
            c = P @ np.append(p, 1)
            inside = abs(c[0]) <= c[3] and abs(c[1]) <= c[3] and 0 <= c[2] <= c[3]
            self.assertEqual(m.sphere_in_frustum(planes, p, 0), inside)

    def test_curves(self):
        P = rng.normal(size=(4, 3))
        np.testing.assert_allclose(m.catmull_rom(*P, 0), P[1])
        np.testing.assert_allclose(m.catmull_rom(*P, 1), P[2])
        eps = 1e-6
        np.testing.assert_allclose((m.bezier(P, 0.3 + eps) - m.bezier(P, 0.3 - eps)) / (2 * eps),
                                   m.bezier_tangent(P, 0.3), atol=1e-6)

    def test_skinning_rigid_cases_agree(self):
        pts = rng.normal(size=(20, 3))
        W = np.zeros((20, 2))
        W[:, 0] = 1
        mats = np.array([m.trs(rng.normal(size=3), rand_quat()) for _ in range(2)])
        want = np.array([m.transform_point(mats[0], p) for p in pts])
        np.testing.assert_allclose(m.skin_linear(pts, W, mats), want, atol=1e-12)
        np.testing.assert_allclose(m.skin_dual_quat(pts, W, mats), want, atol=1e-12)

    def test_ik_reaches_and_keeps_bone_lengths(self):
        start = np.array([[0, 0, 0], [0, 1, 0], [0.1, 2, 0], [0.2, 2.8, 0.1]], dtype=float)
        L = np.linalg.norm(np.diff(start, axis=0), axis=1)
        for solver in (m.fabrik, m.ccd):
            for _ in range(20):
                target = m.normalize(rng.normal(size=3)) * rng.uniform(1.0, 2.4)
                p, _ = solver(start, target, tol=1e-4, max_iter=500)
                self.assertLess(m.length(p[-1] - target), 1e-3)
                np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=0), axis=1), L, atol=2e-4)


class RasterAndGofer(unittest.TestCase):
    def test_meshes_wind_outward(self):
        self.assertAlmostEqual(gofer.box((0, 0, 0), (1, 2, 3)).volume(), 6)
        self.assertAlmostEqual(gofer.cylinder(1, 0, 1, 256).volume(), np.pi, places=3)

    def test_near_clipping_survives_a_triangle_behind_the_camera(self):
        fb = Framebuffer(64, 64)
        P = m.perspective(1.0, 1.0, 0.1, 100)
        tri = np.array([[-5, -1, 5, 1], [5, -1, 5, 1], [0, -1, -50, 1]], dtype=float)
        draw_triangle(fb, tri @ P.T, np.zeros((3, 1)), lambda a: np.zeros((len(a), 3)), cull=False)
        self.assertTrue((fb.ids[40:] == 0).any())       # floor below the horizon is filled
        self.assertTrue((fb.ids[:30] == -1).all())      # and nothing leaks above it

    def test_picking_agrees_with_the_rasterizer(self):
        """Two independent routes to 'what is under this pixel' must agree."""
        scene, cam = gofer.Scene(), gofer.Camera()
        scene.set_pose(gofer.REST)
        W, H = 320, 200
        fb, _ = gofer.render(scene, cam, W, H, samples=1)
        disagree = 0
        for _ in range(600):
            x, y = rng.integers(0, W), rng.integers(0, H)
            node, dist, point = gofer.pick(scene, cam, x + 0.5, y + 0.5, W, H)
            seen = scene.nodes[fb.ids[y, x]] if fb.ids[y, x] >= 0 else None
            disagree += node is not seen
        self.assertEqual(disagree, 0)

    def test_reach_matches_the_law_of_cosines(self):
        scene = gofer.Scene()
        for tip in ([1.2, 0.15, 0.95], [-1.25, 0.15, 0.75], [0.1, 0.7, 1.45]):
            qs = gofer.solve_reach(tip)
            scene.set_pose(qs)
            np.testing.assert_allclose(scene.fingertip(), tip, atol=1e-5)
            wrist = np.array(tip) + [0, gofer.HAND - gofer.BASE_H, 0]
            c = (wrist @ wrist - gofer.UPPER ** 2 - gofer.FORE ** 2) / (2 * gofer.UPPER * gofer.FORE)
            self.assertAlmostEqual(m.quat_to_axis_angle(qs[2])[1], np.arccos(c), places=4)
            down = m.transform_vector(scene.wrist.world_from_local(), m.vec(0, 1, 0))
            np.testing.assert_allclose(down, [0, -1, 0], atol=1e-6)

    def test_pick_and_place_moves_the_block(self):
        scene = gofer.Scene()
        scene.set_pose(gofer.REST)
        block = scene.blocks[1]
        for _ in gofer.pick_and_place(scene, block, gofer.DROP, 4):
            for q in scene.pose():
                self.assertAlmostEqual(np.linalg.norm(q), 1)
        np.testing.assert_allclose(block.world_from_local()[:3, 3], gofer.DROP, atol=1e-5)
        self.assertIsNone(block.parent)


if __name__ == "__main__":
    unittest.main()
