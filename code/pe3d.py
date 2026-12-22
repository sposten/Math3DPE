"""pe3d: the small 3D math library built in "The Pro Enough Guide to 3D Math & Transformations".

Conventions (Section 2 of the guide), used by every function here:
  * right-handed axes: +X right, +Y up, cameras look down their own -Z
  * column vectors: a matrix multiplies from the left, M @ v; B @ A means "A first, then B"
  * angles in radians, positive by the right-hand rule
  * quaternions are (w, x, y, z), scalar first, Hamilton product
  * depth after the perspective divide runs from 0 (near) to 1 (far)
  * front faces are counterclockwise seen from outside; pixels start top-left, y down

Needs only NumPy. It favors being readable over being fast.
"""
import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------- vectors
def vec(*xs):
    return np.array(xs, dtype=float)


def length(v):
    return float(np.linalg.norm(v))


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("cannot normalize a zero-length vector")
    return v / n


def any_perpendicular(v):
    """A unit vector perpendicular to v (cross with the axis v leans on least)."""
    v = normalize(v)
    axis = np.zeros(3)
    axis[np.argmin(np.abs(v))] = 1.0
    return normalize(np.cross(v, axis))


# ---------------------------------------------------------------- matrices
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def cross_matrix(k):
    """K such that K @ v == cross(k, v)."""
    x, y, z = k
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def rot_axis(axis, a):
    """Rodrigues' formula: rotate by angle a about a (normalized here) axis."""
    K = cross_matrix(normalize(axis))
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def translation(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


def linear(A):
    """Lift a 3x3 matrix (rotation, scale, shear...) to 4x4."""
    M = np.eye(4)
    M[:3, :3] = A
    return M


def scaling(s):
    return linear(np.diag(np.broadcast_to(np.asarray(s, dtype=float), 3)))


def trs(t, q, s=1.0):
    """Translate @ Rotate @ Scale: scale first, then rotate, then translate."""
    return translation(t) @ linear(quat_to_matrix(q)) @ scaling(s)


def about_pivot(A, pivot):
    """Apply the 4x4 matrix A as if the pivot point were the origin."""
    pivot = np.asarray(pivot, dtype=float)
    return translation(pivot) @ A @ translation(-pivot)


def transform_point(M, p):
    return (M @ np.append(p, 1.0))[:3]


def transform_vector(M, v):
    return M[:3, :3] @ v


def normal_matrix(M):
    """Inverse transpose of the 3x3 part: the right matrix for surface normals."""
    return np.linalg.inv(M[:3, :3]).T


def transform_normal(M, n):
    return normalize(normal_matrix(M) @ n)


def rigid_inverse(M):
    """Fast inverse, valid ONLY for rotation + translation (no scale, no shear)."""
    R, t = M[:3, :3], M[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


# ---------------------------------------------------------------- camera
def look_at_pose(eye, target, up=(0, 1, 0)):
    """world_from_camera: where the camera is and which way its axes point."""
    eye = np.asarray(eye, dtype=float)
    back = normalize(eye - np.asarray(target, dtype=float))      # camera +Z
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-6:                             # looking along up
        right = any_perpendicular(back)
    right = normalize(right)                                     # camera +X
    true_up = np.cross(back, right)                              # camera +Y
    M = np.eye(4)
    M[:3, :4] = np.column_stack([right, true_up, back, eye])
    return M


def look_at(eye, target, up=(0, 1, 0)):
    """camera_from_world: the view matrix."""
    return rigid_inverse(look_at_pose(eye, target, up))


def orthographic(l, r, b, t, n, f):
    return np.array([[2 / (r - l), 0, 0, -(r + l) / (r - l)],
                     [0, 2 / (t - b), 0, -(t + b) / (t - b)],
                     [0, 0, -1 / (f - n), -n / (f - n)],
                     [0, 0, 0, 1]])


def perspective(fovy, aspect, n, f):
    """Right-handed camera, depth 0 at near and 1 at far."""
    g = 1 / np.tan(fovy / 2)
    return np.array([[g / aspect, 0, 0, 0],
                     [0, g, 0, 0],
                     [0, 0, f / (n - f), n * f / (n - f)],
                     [0, 0, -1, 0]])


def perspective_gl(fovy, aspect, n, f):
    """The same camera with OpenGL's default depth range, -1 at near to +1 at far."""
    P = perspective(fovy, aspect, n, f)
    P[2, 2] = (f + n) / (n - f)
    P[2, 3] = 2 * f * n / (n - f)
    return P


def perspective_reversed(fovy, aspect, n, f=np.inf):
    """Reversed-Z: depth 1 at near, 0 at far (far may be infinite)."""
    P = perspective(fovy, aspect, n, 2 * n)
    if np.isinf(f):
        P[2, 2], P[2, 3] = 0.0, n
    else:
        P[2, 2], P[2, 3] = n / (f - n), n * f / (f - n)
    return P


def ndc_to_pixel(ndc, width, height):
    """NDC x, y in [-1, 1] (y up) to pixels (origin top-left, y down)."""
    return np.array([(ndc[0] + 1) / 2 * width, (1 - ndc[1]) / 2 * height])


def pixel_ray(px, py, width, height, fovy, world_from_camera):
    """World-space ray (origin, unit direction) through a pixel position."""
    g = 1 / np.tan(fovy / 2)
    x = (2 * px / width - 1) * (width / height) / g
    y = (1 - 2 * py / height) / g
    direction = transform_vector(world_from_camera, normalize([x, y, -1.0]))
    return world_from_camera[:3, 3].copy(), direction


# ---------------------------------------------------------------- quaternions
QUAT_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def quat(axis, angle):
    """Unit quaternion for a rotation by angle about axis."""
    return np.append(np.cos(angle / 2), np.sin(angle / 2) * normalize(axis))


def quat_mul(a, b):
    """Hamilton product. As rotations: b first, then a."""
    aw, av, bw, bv = a[0], a[1:], b[0], b[1:]
    return np.append(aw * bw - av @ bv, aw * bv + bw * av + np.cross(av, bv))


def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_rotate(q, v):
    """q v q*, in the cheaper two-cross-product form (q must be unit length)."""
    t = 2 * np.cross(q[1:], v)
    return v + q[0] * t + np.cross(q[1:], t)


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_from_matrix(R):
    """Pick the largest component first so we never divide by something tiny."""
    d = np.array([R[0, 0] + R[1, 1] + R[2, 2],
                  R[0, 0] - R[1, 1] - R[2, 2],
                  R[1, 1] - R[0, 0] - R[2, 2],
                  R[2, 2] - R[0, 0] - R[1, 1]])
    i = int(np.argmax(d))
    s = 2 * np.sqrt(1 + d[i])                       # s = 4 * |largest component|
    wx, wy, wz = R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]
    xy, xz, yz = R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1]
    q = [[s * s / 4, wx, wy, wz],
         [wx, s * s / 4, xy, xz],
         [wy, xy, s * s / 4, yz],
         [wz, xz, yz, s * s / 4]][i]
    return np.array(q) / s


def quat_to_axis_angle(q):
    q = q if q[0] >= 0 else -q                      # choose the short way round
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return vec(0, 1, 0), 0.0
    return q[1:] / s, 2 * np.arctan2(s, q[0])


def quat_between(u, v):
    """Shortest rotation taking direction u to direction v."""
    u, v = normalize(u), normalize(v)
    d = u @ v
    if d < -1 + 1e-9:                               # opposite: any perpendicular axis
        return quat(any_perpendicular(u), np.pi)
    return normalize(np.append(1 + d, np.cross(u, v)))


def nlerp(a, b, t):
    if a @ b < 0:
        b = -b
    return normalize((1 - t) * a + t * b)


def slerp(a, b, t):
    d = a @ b
    if d < 0:                                       # same rotation, shorter road
        b, d = -b, -d
    if d > 0.9995:                                  # nearly equal: avoid 0/0
        return nlerp(a, b, t)
    theta = np.arccos(d)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def euler_yxz_to_matrix(yaw, pitch, roll):
    return rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)


def matrix_to_euler_yxz(R):
    """Returns yaw, pitch, roll. At gimbal lock, roll is set to 0 by choice."""
    pitch = np.arcsin(np.clip(-R[1, 2], -1, 1))
    if abs(R[1, 2]) < 1 - 1e-9:
        return np.arctan2(R[0, 2], R[2, 2]), pitch, np.arctan2(R[1, 0], R[1, 1])
    return np.arctan2(-R[2, 0], R[0, 0]), pitch, 0.0


def integrate_orientation(q, omega, dt):
    """Turn q by the WORLD-space angular velocity omega (rad/s) for dt seconds."""
    angle = np.linalg.norm(omega) * dt
    if angle < 1e-12:
        return q
    return normalize(quat_mul(quat(omega, angle), q))


# ---------------------------------------------------------------- taking matrices apart
def orthonormalize(R):
    """Gram-Schmidt on the columns: fast, trusts the first column most."""
    x = normalize(R[:, 0])
    y = normalize(R[:, 1] - (R[:, 1] @ x) * x)
    return np.column_stack([x, y, np.cross(x, y)])


def nearest_rotation(R):
    """The closest true rotation (via the SVD): fair to all three columns."""
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def decompose_trs(M):
    """Split M into translation, rotation matrix, scale and a shear measure.

    A mirrored matrix (negative determinant) puts the minus sign on X scale.
    shear is the largest |cosine| between columns: 0 means a clean TRS."""
    A = M[:3, :3]
    s = np.linalg.norm(A, axis=0)
    if np.linalg.det(A) < 0:
        s[0] = -s[0]
    B = A / s
    shear = max(abs(B[:, 0] @ B[:, 1]), abs(B[:, 0] @ B[:, 2]), abs(B[:, 1] @ B[:, 2]))
    return M[:3, 3].copy(), nearest_rotation(B), s, float(shear)


# ---------------------------------------------------------------- rays and shapes
def plane_from_points(a, b, c):
    """(n, d) with n @ p + d == 0 on the plane; n follows the CCW winding."""
    n = normalize(np.cross(b - a, c - a))
    return n, -n @ a


def ray_plane(o, d, n, k):
    denom = n @ d
    if abs(denom) < EPS:
        return None                                 # parallel
    t = -(n @ o + k) / denom
    return t if t >= 0 else None


def ray_sphere(o, d, center, radius):
    """Nearest hit t >= 0, or None. d must be unit length."""
    m = o - center
    b = m @ d
    # distance^2 from the center to the ray's line, computed the stable way
    h2 = radius ** 2 - np.sum((m - b * d) ** 2)
    if h2 < 0:
        return None
    h = np.sqrt(h2)
    t = -b - h if -b - h >= 0 else -b + h
    return t if t >= 0 else None


def ray_box(o, d, lo, hi):
    """Slab test for an axis-aligned box. Returns the entry t (0 if inside) or None."""
    tmin, tmax = 0.0, np.inf
    for i in range(3):
        if abs(d[i]) < EPS:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None                         # parallel to the slab, outside it
            continue
        t1, t2 = (lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin if tmin <= tmax else None


def ray_triangle(o, d, a, b, c, cull=False):
    """Moller-Trumbore. Returns (t, u, v) with hit = (1-u-v)a + ub + vc, or None."""
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = e1 @ p                                    # > 0 when we see the front face
    if (cull and det < EPS) or abs(det) < EPS:
        return None
    s = o - a
    u = s @ p / det
    if u < 0 or u > 1:
        return None
    q = np.cross(s, e1)
    v = d @ q / det
    if v < 0 or u + v > 1:
        return None
    t = e2 @ q / det
    return (t, u, v) if t >= 0 else None


def barycentric(p, a, b, c):
    """Weights (wa, wb, wc) of p, which should lie in the triangle's plane."""
    n = np.cross(b - a, c - a)
    nn = n @ n
    wa = np.cross(c - b, p - b) @ n / nn
    wb = np.cross(a - c, p - c) @ n / nn
    return np.array([wa, wb, 1 - wa - wb])


def closest_on_segment(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return a + t * ab


def frustum_planes(clip_from_world):
    """Six (n, d) planes, normals pointing inward, for depth range 0..1."""
    r = clip_from_world
    rows = [r[3] + r[0], r[3] - r[0], r[3] + r[1], r[3] - r[1], r[2], r[3] - r[2]]
    return [(p[:3] / np.linalg.norm(p[:3]), p[3] / np.linalg.norm(p[:3])) for p in rows]


def sphere_in_frustum(planes, center, radius):
    return all(n @ center + d >= -radius for n, d in planes)


def box_in_frustum(planes, lo, hi):
    """Conservative: may keep a box that is just outside a corner, never drops a visible one."""
    c, h = (lo + hi) / 2, (hi - lo) / 2
    return all(n @ c + d >= -np.abs(n) @ h for n, d in planes)


# ---------------------------------------------------------------- tangent space
def triangle_tangent(p, uv):
    """Tangent (direction of +U) and handedness sign for one triangle."""
    e1, e2 = p[1] - p[0], p[2] - p[0]
    (du1, dv1), (du2, dv2) = uv[1] - uv[0], uv[2] - uv[0]
    det = du1 * dv2 - du2 * dv1
    t = (dv2 * e1 - dv1 * e2) / det
    b = (du1 * e2 - du2 * e1) / det
    n = np.cross(e1, e2)
    return normalize(t), float(np.sign(np.cross(n, t) @ b))


def tangent_frame(n, t, sign):
    """Columns T, B, N: world_from_tangent."""
    n = normalize(n)
    t = normalize(t - (t @ n) * n)
    return np.column_stack([t, sign * np.cross(n, t), n])


# ---------------------------------------------------------------- skinning
def skin_linear(points, weights, skin_mats):
    """Linear blend skinning. weights: (V, J); skin_mats: (J, 4, 4)."""
    h = np.column_stack([points, np.ones(len(points))])
    blended = np.einsum("vj,jab->vab", weights, skin_mats)
    return np.einsum("vab,vb->va", blended, h)[:, :3]


def dual_quat(R, t):
    """Rigid transform as (real, dual) quaternions."""
    r = quat_from_matrix(R)
    return r, 0.5 * quat_mul(np.append(0.0, t), r)


def skin_dual_quat(points, weights, skin_mats):
    """Dual quaternion skinning (rigid joint transforms only)."""
    dqs = [dual_quat(M[:3, :3], M[:3, 3]) for M in skin_mats]
    out = np.empty_like(points)
    for v, (p, w) in enumerate(zip(points, weights)):
        pivot = dqs[int(np.argmax(w))][0]
        real, dual = np.zeros(4), np.zeros(4)
        for wj, (r, d) in zip(w, dqs):
            sgn = 1.0 if r @ pivot >= 0 else -1.0   # keep them in one hemisphere
            real += sgn * wj * r
            dual += sgn * wj * d
        n = np.linalg.norm(real)
        real, dual = real / n, dual / n
        t = 2 * quat_mul(dual, quat_conj(real))[1:]
        out[v] = quat_rotate(real, p) + t
    return out


# ---------------------------------------------------------------- curves
def bezier(P, t):
    """De Casteljau: repeated lerps. P is any number of control points."""
    P = np.array(P, dtype=float)
    while len(P) > 1:
        P = (1 - t) * P[:-1] + t * P[1:]
    return P[0]


def bezier_tangent(P, t):
    P = np.asarray(P, dtype=float)
    return (len(P) - 1) * bezier(P[1:] - P[:-1], t)


def catmull_rom(p0, p1, p2, p3, t):
    """Uniform Catmull-Rom segment from p1 to p2."""
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def bspline(p0, p1, p2, p3, t):
    """Uniform cubic B-spline segment: smoother, but skips the control points."""
    return ((1 - t) ** 3 * p0 + (3 * t ** 3 - 6 * t ** 2 + 4) * p1
            + (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) * p2 + t ** 3 * p3) / 6


def rotation_minimizing_frames(points, tangents, first_normal):
    """Double reflection: carry a normal along a curve with no needless twist."""
    r = normalize(first_normal - (first_normal @ tangents[0]) * tangents[0])
    out = [r]
    for i in range(len(points) - 1):
        v1 = points[i + 1] - points[i]
        c1 = v1 @ v1
        rl = r - 2 / c1 * (v1 @ r) * v1             # first mirror
        tl = tangents[i] - 2 / c1 * (v1 @ tangents[i]) * v1
        v2 = tangents[i + 1] - tl
        c2 = v2 @ v2
        r = rl if c2 < 1e-18 else rl - 2 / c2 * (v2 @ rl) * v2     # second mirror
        out.append(r)
    return np.array(out)


# ---------------------------------------------------------------- inverse kinematics
def fabrik(joints, target, tol=1e-4, max_iter=50):
    """Forward And Backward Reaching IK. Returns (new joints, iterations used)."""
    p = np.array(joints, dtype=float)
    target = np.asarray(target, dtype=float)
    L = np.linalg.norm(np.diff(p, axis=0), axis=1)
    root = p[0].copy()
    if np.linalg.norm(target - root) > L.sum():     # out of reach: point straight at it
        u = normalize(target - root)
        for i, l in enumerate(L):
            p[i + 1] = p[i] + l * u
        return p, 0
    for it in range(1, max_iter + 1):
        p[-1] = target                              # backward: tip to root
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i + 1] + L[i] * normalize(p[i] - p[i + 1])
        p[0] = root                                 # forward: root to tip
        for i in range(len(p) - 1):
            p[i + 1] = p[i] + L[i] * normalize(p[i + 1] - p[i])
        if np.linalg.norm(p[-1] - target) < tol:
            return p, it
    return p, max_iter


def ccd(joints, target, tol=1e-4, max_iter=200):
    """Cyclic Coordinate Descent: turn one joint at a time to aim the tip at the target."""
    p = np.array(joints, dtype=float)
    target = np.asarray(target, dtype=float)
    for it in range(1, max_iter + 1):
        for i in range(len(p) - 2, -1, -1):
            to_tip, to_goal = p[-1] - p[i], target - p[i]
            if min(np.linalg.norm(to_tip), np.linalg.norm(to_goal)) < 1e-9:
                continue
            q = quat_between(to_tip, to_goal)
            for j in range(i + 1, len(p)):
                p[j] = p[i] + quat_rotate(q, p[j] - p[i])
        if np.linalg.norm(p[-1] - target) < tol:
            return p, it
    return p, max_iter
