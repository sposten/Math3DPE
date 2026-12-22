# The "Pro Enough" Guide to 3D Math & Transformations

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! Every 3D game, robot, film shot, CAD viewer and AR filter runs on the same surprisingly small pile of math: a few kinds of matrix, one odd four-number object called a quaternion, and a handful of ways to ask "what does this line hit?" If you've ever watched your spaceship render inside out, your camera flip upside down, or your imported model lie on its back, you've already met this math. You just met it from the wrong side.

Here's the good news. Almost none of it is hard on its own. What makes 3D feel cursed is that there are about six two-way choices (left or right hand, Y or Z up, rows or columns, degrees or radians, W first or last, depth up or down), every tool picks differently, and most tutorials don't tell you which they picked. Get one wrong and everything still *runs*. It just runs on the moon.

You don't need to derive all of this from memory. You need to be **Pro Enough**: able to say which space a number lives in, build a transform in the right order, read a rotation in any of its four costumes, follow one vertex from a model file to a pixel, and find the flipped sign when something looks wrong. We'll state our own conventions once, near the start, hold to them in every line, and show you how to translate to everybody else's.

The layout: **Part 1** covers coordinate systems and the convention mess. **Part 2** builds transforms, hierarchies, cameras and projections, and follows a single vertex all the way to the screen. **Part 3** is rotation done properly, quaternions included. **Part 4** is the geometry toolbox: rays, triangles, frustums, normal maps, skinning, curves and inverse kinematics. **Part 5** is the running project, **Project Gofer**: a software renderer and a robot arm that *goes for* whatever you click, built from the guide's own math library with nothing but NumPy. **Part 6** covers floating-point trouble, a peek at dual quaternions and geometric algebra, and the playbook called "My object is inside out, mirrored, or on the moon." Then come a cheat sheet, a glossary, places to learn more, and answers.

**Prerequisites:** basic vectors and matrices. If "matrix times vector" and "dot product" are fuzzy, read *The "Pro Enough" Guide to Linear Algebra* first (its Sections 3–14, plus the first camera in Sections 29–32); this guide recaps quickly and then goes much deeper. *Trigonometry* helps with sines and cosines, and *Calculus* helps in two spots (curves and spinning things).

*Last updated: December 2026. The math is settled, but engines and file formats do change their conventions between versions, so check the tables in Sections 4 and 18 against the current documentation for the tool you use.*

---

## Part 1: Spaces, Points and Conventions

<style>p:has(> img:only-child) { break-after: avoid; } .mermaid-figure:has(+ p > em:first-child) { break-after: avoid; }</style>

### 1. Why 3D Math? (And the 90-Second History Lesson)

#### Why You'll Actually Use It

You can go a long way in a modern engine without writing a matrix. Then one of these happens:

- **You attach a sword to a hand** and it ends up at the character's feet, sideways. That's a hierarchy problem (Section 9).
- **You click on a thing** and need to know which thing. That's a ray cast (Sections 22–24 and 34).
- **You import a model** and it's lying down, a hundred times too big, or mirrored. Conventions (Section 4).
- **You blend two rotations** and the object takes the scenic route. Quaternion signs (Sections 18 and 19).
- **You stretch an object** and its lighting goes wrong. Normals (Section 5).
- **Distant surfaces flicker** as the camera moves. Depth precision (Section 14).

Robotics, drones, medical imaging, photogrammetry, mapping, 3D printing and molecular modeling all hit the same list under different names. A robot arm and an animated elbow are the same math; only the consequences of a sign error differ.

#### The 90-Second Origin Story

1. **1775–76: Leonhard Euler** showed that however a rigid body has been turned about a fixed point, one single rotation about one axis gets you there. Every rotation method in Part 3 leans on that fact.
2. **1840: Olinde Rodrigues** published how two rotations combine into one, using half-angles. He had the machinery of quaternions three years before they had a name.
3. **1843: William Rowan Hamilton**, walking along a canal in Dublin, realized that three-number "3D complex numbers" don't work but *four*-number ones do. He called them **quaternions** and famously scratched the formula into Brougham Bridge.
4. **The 1880s: Josiah Willard Gibbs and Oliver Heaviside** pulled the dot and cross product out of the quaternion product and made vector analysis from the pieces. Vectors won the textbooks; quaternions went into storage.
5. **The 1960s: computer graphics is born.** Ivan Sutherland's Sketchpad (1963) and his head-mounted display (1968), and Lawrence Roberts's use of homogeneous coordinates, gave us the matrix pipeline. By the mid-1970s Ed Catmull had described the z-buffer.
6. **1985: Ken Shoemake** showed the graphics community how to animate rotations with quaternions and a trick called **slerp**. Quaternions came out of storage and never went back.

> **Try It Yourself (3 mins):** Pick up your phone and hold it upright facing you. (a) Tip it 90° away from you about its bottom edge, then turn it 90° clockwise as seen from above. (b) Reset, and do the same two turns in the other order. Do you end in the same pose? You've just shown that 3D rotations don't commute, which is the reason half of this guide exists.

### 2. Your Lab, and the Conventions We'll Keep

#### The Lab

You need Python 3 and NumPy. The easiest route is [`uv`](https://docs.astral.sh/uv/), which fetches what a script needs without touching your system:

```bash
git clone https://github.com/sposten/Math3DPE.git && cd Math3DPE
uv run --no-project --with numpy --with scipy python code/test_pe3d.py   # run the tests
uv run --no-project --with numpy python -i -c "import sys; sys.path.insert(0, 'code')"
```

The repo's `code/` folder holds everything we build:

| File | What it is |
| :--- | :--- |
| `pe3d.py` | The math library: about 550 lines, one short function per idea |
| `raster.py` | A software rasterizer (Section 32) |
| `gofer.py` | The robot arm project (Part 5) |
| `test_pe3d.py` | Tests, with SciPy as an independent second opinion on rotations |
| `check_guide.py` | Runs every Python block in this guide and compares the printed output |
| `answers.py` | Computes the numbers in Appendix D |

Every Python block below assumes these four lines came first:

```python
import numpy as np
import pe3d as m
rad = np.radians                                   # degrees in, radians out
np.set_printoptions(precision=4, suppress=True)
```

You'll sometimes see `-0.` in the output. That's floating point's way of writing "zero, arrived at from below," and it's harmless.

#### Our Conventions

Tape this to your monitor. It holds in every formula, figure and code block in the guide unless a sentence says otherwise out loud.

| Question | Our answer |
| :--- | :--- |
| Handedness | **Right-handed.** Point your right hand's fingers along +X, curl them toward +Y, and your thumb is +Z. |
| Axes | **+X right, +Y up, +Z toward the viewer.** A camera looks down its own **−Z**. |
| Vectors | **Column vectors.** A matrix multiplies from the left: $\mathbf{p}' = M\mathbf{p}$. In a product $BA$, $A$ happens first. |
| Angles | **Radians** in code (degrees in prose, because we're human). Positive means counterclockwise when the axis points at you. |
| Quaternions | **$(w, x, y, z)$**, scalar first, with Hamilton's product. |
| Depth | After the perspective divide, depth runs **0 at the near plane to 1 at the far plane.** |
| Screen | NDC has +Y up; pixels start at the **top left** with +Y down. |
| Triangles | Front faces are **counterclockwise** seen from outside. |
| Units | Meters. |

Why these? The axes, units and winding match glTF files (though glTF stores quaternions with $w$ last; Section 18), column vectors match the math textbooks, and the 0-to-1 depth range matches Direct3D, Metal, Vulkan and WebGPU. None of them is *correct*. They're just ours.

One warning if you came from the Linear Algebra guide: its first camera (its Section 31) used OpenGL's default depth range, −1 to 1. Section 11 here derives both.

> [!IMPORTANT]
> **Write your project's conventions down in one place,** in the README or at the top of the math file. The nastiest 3D bugs aren't wrong math; they're two correct pieces of math that disagree about a convention nobody wrote down.

> **Try It Yourself (4 mins):** Using the table, and your right hand: (a) a camera at the origin with no rotation sees a point at $(0, 0, -5)$. In front or behind? (b) You turn an object by +90° about Y. Where does its +Z axis end up pointing? (c) Check (b) with `m.rot_y(rad(90)) @ m.vec(0, 0, 1)`.

### 3. Vectors as 3D Tools: A Five-Minute Recap

#### Two Products, Four Questions

The Linear Algebra guide teaches the dot and cross products from scratch (its Sections 5 and 6). Here's the version you'll use at work: each one answers questions.

**The dot product** $\mathbf{a}\cdot\mathbf{b} = a_xb_x + a_yb_y + a_zb_z = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$ is a number. It tells you:

- *Are these facing the same way?* Positive: yes, roughly. Zero: perpendicular. Negative: facing apart. An enemy at offset $\mathbf{d}$ is in front of you when $\mathbf{d}\cdot\text{forward} > 0$. No angles, no trig.
- *How far along this direction?* If $\mathbf{u}$ has length 1, then $\mathbf{a}\cdot\mathbf{u}$ is the length of $\mathbf{a}$'s shadow on $\mathbf{u}$.

**The cross product** $\mathbf{a}\times\mathbf{b}$ is a vector, perpendicular to both, with length $\|\mathbf{a}\|\|\mathbf{b}\|\sin\theta$. It tells you:

- *Which way is this surface facing?* For a triangle with corners $A, B, C$, the normal is $(B-A)\times(C-A)$, normalized.
- *Which way do I turn, and about what axis?* Crossing "where I'm facing" with "where I want to face" gives the axis to turn around.

Order matters: $\mathbf{a}\times\mathbf{b} = -\mathbf{b}\times\mathbf{a}$. A swapped cross product is one of the classic ways to turn a model inside out.

#### Worked Example: Is the Guard Looking at You?

A guard stands at $(2, 0, 1)$ facing $\mathbf{f} = (0, 0, -1)$, with a 90° field of view. You're at $(4, 0, -3)$. The offset is $\mathbf{d} = (2, 0, -4)$, with length $\sqrt{20}\approx 4.472$. The cosine of the angle between them is

$$
\frac{\mathbf{f}\cdot\mathbf{d}}{\|\mathbf{d}\|} = \frac{4}{4.472} \approx 0.894.
$$

Half of 90° is 45°, and $\cos 45° \approx 0.707$. Since $0.894 > 0.707$, you're inside the cone. (Bigger cosine means smaller angle; that inequality trips everyone once.) To know which *side* you're on, cross: $\mathbf{f}\times\mathbf{d}$ has a Y component that's negative here, which by the right-hand rule means the turn is clockwise seen from above, so you're to the guard's right.

```python
guard, facing, you = m.vec(2, 0, 1), m.vec(0, 0, -1), m.vec(4, 0, -3)
d = you - guard
cos_angle = facing @ d / m.length(d)
print(round(cos_angle, 4), cos_angle > np.cos(rad(45)))
print(np.cross(facing, d))
```

```text
0.8944 True
[ 0. -2.  0.]
```

In NumPy, `@` between two 1D arrays is the dot product.

#### Two Habits That Prevent Pain

1. **Normalize directions when you create them,** not when you use them. When the lighting is oddly bright or dim, un-normalized normals are the first suspect. Our `normalize` raises an error on a zero vector instead of quietly returning `nan`, because `nan` spreads: one bad value poisons every sum it touches.
2. **Compare squared lengths.** "Is it within 5 m?" is `d @ d < 25`. No square root needed.

> **Try It Yourself (5 mins):** (a) For the triangle $A=(0,0,0)$, $B=(2,0,0)$, $C=(0,0,-2)$, compute the normal by hand. Does it face up or down? (b) What single change to the inputs flips it? (c) What's the triangle's area, using the cross product's length?

### 4. The Handedness and Up-Axis Mess

#### Two Independent Choices

Hold up both hands with thumb, index and middle finger at right angles: thumb X, index Y, middle Z. No amount of turning makes one hand match the other. That's **handedness**, and it's the only truly irreconcilable difference between coordinate systems: to convert between them you must *mirror* something.

**Which axis points up** is a separate, weaker choice. Two right-handed systems with different up axes differ only by a rotation.

![Four small sets of 3D axes above a floor grid. Right-handed Y up, used by this guide, glTF and Godot, has X right, Y up and Z toward the viewer. Left-handed Y up, used by Unity and classic Direct3D, has Z pointing away. Right-handed Z up, used by Blender, has Y pointing away. Left-handed Z up, used by Unreal Engine, has X pointing away and Y right.](figures/handedness.svg)

*Figure 1. The four combinations you'll meet, all seen from the same spot. X is solid orange, Y is solid blue, Z is dashed.*

#### Who Uses What

Checked against each project's documentation in December 2026 (Blender 5.3 was checked by running it):

| Tool or format | Hand | Up | "Forward" | Default length unit |
| :--- | :--- | :--- | :--- | :--- |
| **This guide** | Right | +Y | −Z (cameras) | meter |
| **glTF 2.0** | Right | +Y | A model's front faces **+Z**; cameras look down −Z | meter |
| **Blender** | Right | +Z | Cameras look down their local −Z; characters usually face −Y | meter |
| **Godot 4** | Right | +Y | −Z (cameras and `looking_at`) | meter |
| **Unity** | **Left** | +Y | +Z | meter, by convention |
| **Unreal Engine 5** | **Left** | +Z | +X, with +Y right | centimeter |

And the graphics APIs, which only care about the very end of the pipeline: the clip volume and the screen.

| API | Depth after the divide | +Y after the divide | Pixel origin |
| :--- | :--- | :--- | :--- |
| **OpenGL** (default) | −1 to 1 | up | bottom left |
| **Direct3D 11 / 12** | 0 to 1 | up | top left |
| **Metal** | 0 to 1 | up | top left |
| **WebGPU** | 0 to 1 | up | top left |
| **Vulkan** | 0 to 1 | **down** | top left |

A few footnotes that save hours:

- OpenGL 4.5's `glClipControl` can switch to a 0-to-1 depth range. Vulkan lets you pass a *negative viewport height* (core since Vulkan 1.1) to flip Y so your matrices match everyone else's.
- **An API doesn't dictate your world.** Direct3D was historically left-handed, but Microsoft's own documentation says modern Direct3D doesn't strongly require either. You can run a right-handed world on any of these; your projection matrix does the adapting.
- Unity is left-handed in the world, but the matrix you get from `Camera.worldToCameraMatrix` follows the OpenGL habit, with the camera looking down −Z. Yes, inside one engine.

#### Converting Between Them

Write the target axes in terms of the source axes, and the matrix falls out. **Blender to glTF:** Blender's up (+Z) must become +Y, and Blender's "away" (+Y) must become −Z. X stays put:

$$
\begin{pmatrix} x' \\ y' \\ z' \end{pmatrix}
=
\begin{pmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & -1 & 0 \end{pmatrix}
\begin{pmatrix} x \\ y \\ z \end{pmatrix}
\quad\Longrightarrow\quad (x, y, z) \to (x, z, -y).
$$

Its determinant is $+1$: a pure rotation ($-90°$ about X). Triangles keep their winding and nothing is mirrored. That's what the glTF exporter's **+Y Up** option (on by default) does for you.

**Our system to Unity's:** flip Z, $(x, y, z) \to (x, y, -z)$, with determinant $-1$. That's a mirror, so you must also **reverse the winding of every triangle**, and convert rotations with the sandwich rule: if $C$ is the conversion matrix, then a transform $M$ becomes $C M C^{-1}$.

```python
blender_to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
ours_to_unity = np.diag([1, 1, -1])
print("determinants:", round(np.linalg.det(blender_to_gltf)), round(np.linalg.det(ours_to_unity)))
print("Blender up becomes", blender_to_gltf @ [0, 0, 1])

R = m.rot_y(rad(30))                                     # a turn in our world
R_unity = ours_to_unity @ R @ np.linalg.inv(ours_to_unity)
print(np.allclose(R_unity, m.rot_y(rad(-30))))
```

```text
determinants: 1 -1
Blender up becomes [0 1 0]
True
```

The last line says a +30° turn about Y in our world has the matrix of a −30° turn once Z is flipped. The *motion you see* is identical; the number changed sign because the mirror swapped which way counts as positive.

> [!CAUTION]
> **Never fix an axis mismatch by scaling one axis by −1 on the object.** It looks right for a minute. Then the winding is backward, the normals point inward, physics complains, and your animations bend the wrong way. Convert the *data* once, at import, and keep the scene clean.

> **Try It Yourself (6 mins):** (a) Write the $3\times3$ matrix that takes Unreal coordinates (X forward, Y right, Z up) to ours (X right, Y up, −Z forward). (b) What's its determinant, and what does that tell you about triangles? (c) Where does the Unreal point $(300, 100, 50)$, in centimeters, land in our world in meters?

### 5. Points, Vectors and Normals Are Three Different Things

#### Same Three Numbers, Three Behaviors

$(1, 2, 3)$ might be a place, a direction, or the way a surface faces. The computer can't tell, and each one transforms differently:

| Kind | Example | Translate it? | Transform it with |
| :--- | :--- | :--- | :--- |
| **Point** | A vertex, a spawn position | Yes | The full matrix, with $w = 1$ |
| **Vector** | Velocity, an edge, an offset | No | The $3\times3$ part ($w = 0$) |
| **Normal** | The way a surface faces | No | The **inverse transpose** of the $3\times3$ part |

The first two are covered in the Linear Algebra guide (its Section 30): the fourth coordinate, $w$, switches translation on for points and off for vectors. The third is the one that bites.

#### Why Normals Are Special

A normal's job isn't to point somewhere; it's to be *perpendicular to the surface*. Stretch the surface sideways and the job changes. Take a 45° ramp and scale it by 2 along X. The ramp gets shallower, so its normal should tip *up*. But multiplying the normal by the same matrix stretches it sideways too, and it leans *over*.

![Three panels. A half circle with outward arrows; the same circle stretched into an ellipse with arrows transformed by the same matrix, which lean sideways and are no longer perpendicular; and the ellipse with arrows transformed by the inverse transpose, which are perpendicular again.](figures/normals.svg)

*Figure 2. Scale by 2 in X and 0.7 in Y. Short gray lines are the surface's tangents; a real normal must be square to them.*

#### Deriving the Fix

Let $\mathbf{t}$ be a direction lying in the surface and $\mathbf{n}$ the normal, so $\mathbf{n}^\mathsf{T}\mathbf{t} = 0$. The surface transforms by $M$, so $\mathbf{t}' = M\mathbf{t}$. We want a matrix $G$ with $\mathbf{n}' = G\mathbf{n}$ still perpendicular:

$$
(G\mathbf{n})^\mathsf{T}(M\mathbf{t}) = \mathbf{n}^\mathsf{T}\,G^\mathsf{T}M\,\mathbf{t} = 0.
$$

That's guaranteed if $G^\mathsf{T}M$ is the identity, which means

$$
G = (M^{-1})^\mathsf{T}.
$$

The **inverse transpose**. Then renormalize, because the length isn't preserved. For a pure rotation $M^{-1} = M^\mathsf{T}$, so $G = M$ and you never notice the difference. For a uniform scale $G$ is just $M$ times a constant, and renormalizing hides it. Only **non-uniform scale and shear** expose the bug, which is why it survives in codebases for years.

#### The Failure, in Numbers

The ramp $x + y = \text{constant}$ has normal $(1, 1, 0)/\sqrt2$ and contains the direction $(1, -1, 0)$. Scale by $(2, 1, 1)$:

```python
M = m.scaling((2, 1, 1))
n = m.normalize([1, 1, 0])
along = m.vec(1, -1, 0)                       # lies in the ramp
new_along = m.transform_vector(M, along)

wrong = m.normalize(m.transform_vector(M, n))
right = m.transform_normal(M, n)              # inverse transpose, renormalized
print("wrong", wrong, "dot surface:", round(wrong @ new_along, 4))
print("right", right, "dot surface:", round(right @ new_along, 4))
```

```text
wrong [0.8944 0.4472 0.    ] dot surface: 1.3416
right [0.4472 0.8944 0.    ] dot surface: 0.0
```

A dot product of 1.34 where there should be 0: the "wrong" normal isn't perpendicular to anything useful. The right one is $(1, 2, 0)/\sqrt5$, tipped up, as intuition said.

The other route is to skip transforming normals and recompute them with a cross product of transformed edges. For a mirror ($\det < 0$), the inverse transpose keeps outward normals pointing outward, but the triangle's *winding* flips, so a recomputed normal comes out backward unless you reverse the order.

> [!TIP]
> **Planes transform like normals too.** Write a plane as four numbers $(n_x, n_y, n_z, d)$ and transform it with the inverse transpose of the full $4\times4$. That handles the offset $d$ for free.

> **Try It Yourself (5 mins):** A slope has unit normal $(0.6, 0.8, 0)$. The object is scaled by $(1, 3, 1)$. (a) Compute the correct new normal by hand: for a pure scale, the inverse transpose just *divides* each component by its scale. (b) Is the slope now steeper or shallower? (c) Check with `m.transform_normal`.

### 6. Rows, Columns and Memory: Three Questions, Not One

#### The Confusion

"Is it row-major or column-major?" is asked about once a minute somewhere on Earth, and usually the person means something else. There are **three separate questions**:

1. **Row vectors or column vectors?** A *math* question: do you write $M\mathbf{p}$ or $\mathbf{p}M$?
2. **Row-major or column-major storage?** A *memory* question: when a matrix is flattened to 16 numbers, do neighbors in memory walk along a row or down a column?
3. **What does `M[a][b]` mean?** A *syntax* question: row first or column first?

They're independent. Changing one never forces another.

#### Question 1: The Math

With column vectors, a translation lives in the last **column** and products read right to left. With row vectors, everything is transposed: the translation lives in the last **row** and products read left to right:

$$
\mathbf{p}' = C\,B\,A\,\mathbf{p}
\qquad\text{versus}\qquad
\mathbf{p}'^\mathsf{T} = \mathbf{p}^\mathsf{T} A^\mathsf{T} B^\mathsf{T} C^\mathsf{T}.
$$

Same transform, mirrored bookkeeping. glTF, OpenGL tradition, Unity's `Matrix4x4`, Godot, Blender and nearly all math books use column vectors. DirectXMath and Unreal's `FMatrix` use row vectors.

#### Questions 2 and 3: The Memory

Here's a translation by $(7, 8, 9)$, flattened both ways:

```python
T = m.translation([7, 8, 9])
print("row-major    ", T.ravel(order="C").astype(int))
print("column-major ", T.ravel(order="F").astype(int))
row_vector_version = T.T                          # what DirectXMath would hold
print("row vectors, row-major:", row_vector_version.ravel(order="C").astype(int))
```

```text
row-major     [1 0 0 7 0 1 0 8 0 0 1 9 0 0 0 1]
column-major  [1 0 0 0 0 1 0 0 0 0 1 0 7 8 9 1]
row vectors, row-major: [1 0 0 0 0 1 0 0 0 0 1 0 7 8 9 1]
```

Look at the second and third lines. **Column vectors stored column-major and row vectors stored row-major are the same 16 numbers in the same order.** The two differences cancel. That's why a matrix can often be handed from a "DirectX-style" library to a "column-major" shader with no transpose at all, and why people conclude, wrongly, that the two conventions are the same thing.

| Library or language | Vectors | Storage | Translation sits at |
| :--- | :--- | :--- | :--- |
| This guide, in NumPy | column | row-major (NumPy's default) | elements 3, 7, 11 |
| glTF files | column | column-major | 12, 13, 14 |
| Unity `Matrix4x4` | column | column-major | 12, 13, 14 |
| DirectXMath, Unreal `FMatrix` | **row** | row-major | 12, 13, 14 |
| GLSL, WGSL, Metal shaders | column by habit | column-major | 12, 13, 14 |
| HLSL | either: `mul(M, v)` or `mul(v, M)` | column-major by default, switchable | depends |

And question 3: NumPy's `M[0, 3]` is row 0, column 3. In GLSL, `M[3][0]` is column 3, row 0. Same element, opposite spelling.

#### The One Test That Settles It

When you meet an unknown matrix library, don't read forum arguments. Build a translation by $(7, 8, 9)$ and do two things: print the 16 raw numbers, and transform the point $(0, 0, 0)$. If the numbers 7, 8, 9 are at positions 12–14 you know the memory layout matches the usual GPU one; whichever multiplication order moves the origin to $(7, 8, 9)$ is the math convention. Two minutes, no arguments.

> [!NOTE]
> **NumPy and rows of points.** We often store many points as rows of an $N\times3$ array, one per vertex. To transform them all at once, use the transposed form: `P @ R.T + t`. That isn't a change of convention, just $(R\mathbf{p})^\mathsf{T} = \mathbf{p}^\mathsf{T}R^\mathsf{T}$ applied to every row.

> **Try It Yourself (5 mins):** You receive 16 floats from a file: `1 0 0 0  0 1 0 0  0 0 1 0  5 6 7 1`. (a) If the file says "column-major, column vectors," what does the matrix do? (b) What if it says "row-major, row vectors"? (c) What happens if you load it with `np.array(f).reshape(4, 4)` and use it with this guide's conventions, and what's the fix?

## Part 2: Building Transforms, From Model to Pixel

### 7. The 4×4 Matrix, Read Like a Sentence

#### Why 4×4

A $3\times3$ matrix can rotate, scale, shear and mirror, but it always leaves the origin where it is, so it can't move anything. Adding a fourth coordinate, $w$, fixes that (the Linear Algebra guide's Section 30 shows why). What matters here is learning to *read* the result.

$$
M = \begin{pmatrix}
\mathbf{x} & \mathbf{y} & \mathbf{z} & \mathbf{t} \\
0 & 0 & 0 & 1
\end{pmatrix}
$$

The columns are the whole story. $\mathbf{x}$, $\mathbf{y}$, $\mathbf{z}$ are **where the object's own axes end up**, and $\mathbf{t}$ is **where its origin ends up**. If someone hands you this matrix:

$$
\begin{pmatrix}
0 & 0 & 2 & 5 \\
0 & 2 & 0 & 1 \\
-2 & 0 & 0 & 0 \\
0 & 0 & 0 & 1
\end{pmatrix}
$$

you can read it aloud. The object sits at $(5, 1, 0)$. Its X axis points along $-Z$ and its Z axis along $+X$, so it has been turned $+90°$ about Y. Every column has length 2, so it's twice its original size. That's the whole pose, no calculator needed.

#### The Debugging Superpower

Reading columns catches bugs before you render anything:

| You see | It means |
| :--- | :--- |
| Column lengths all 1, columns perpendicular | Pure rotation: safe |
| Column lengths differ | Non-uniform scale: watch your normals |
| Columns not perpendicular | Shear crept in (Section 20) |
| Determinant of the $3\times3$ part is negative | The object is mirrored |
| Bottom row isn't $(0, 0, 0, 1)$ | It's a projection, or the matrix is transposed |
| 5, 1, 0 on the bottom row instead of the right column | Row-vector convention, or a missing transpose |

#### Affine, Rigid, Projective

Three families, each containing the one before:

- **Rigid:** rotation and translation only. Distances and angles survive. Robots, cameras and rigid bodies live here.
- **Affine:** adds scale, shear and mirroring. Parallel lines stay parallel.
- **Projective:** the bottom row does something, so a divide by $w$ follows. Parallel lines may meet. Only cameras (and shadow maps, which are cameras) need it.

#### Inverses: Know Which Shortcut You're Allowed

The inverse answers "where is this in *your* coordinates?" For a rigid matrix it's nearly free: undo the translation, then undo the rotation, and a rotation's inverse is its transpose.

$$
M^{-1} = \begin{pmatrix} R^\mathsf{T} & -R^\mathsf{T}\mathbf{t} \\ \mathbf{0} & 1 \end{pmatrix}
$$

The catch: this is **only** true without scale. Use it on a scaled object and you get a wrong answer with no error message.

```python
rigid = m.trs([5, 1, 0], m.quat((0, 1, 0), rad(90)))
scaled = m.trs([5, 1, 0], m.quat((0, 1, 0), rad(90)), 2)
print(np.allclose(m.rigid_inverse(rigid), np.linalg.inv(rigid)))
print(np.allclose(m.rigid_inverse(scaled), np.linalg.inv(scaled)))
```

```text
True
False
```

> **Try It Yourself (4 mins):** Without a computer, write the $4\times4$ matrix for an object at $(0, 3, -2)$, half size, turned 180° about Y. Then check it with `m.trs([0, 3, -2], m.quat((0, 1, 0), rad(180)), 0.5)`.

### 8. Scale, Rotate, Translate: Order and Pivots

#### The Standard Recipe

Nearly every engine stores an object's placement as three separate things: a translation, a rotation and a scale. The matrix is built as

$$
M = T\,R\,S,
$$

read right to left: **scale first, then rotate, then translate.** It's called "TRS" for the way the product is written, even though S happens first. glTF specifies exactly this order. Each step works about the object's own origin before the object leaves home, so each knob does what its name says. Scramble the order and they interfere:

- **Rotate, then non-uniform scale** ($SR$): the object gets squashed along the *parent's* axes, not its own. A rotated box turns into a slanted diamond. That's shear.
- **Translate, then rotate** ($RT$): the object swings around the parent's origin in a big arc.
- **Translate, then scale** ($ST$): the offset gets scaled too, so growing an object also moves it.

```python
T, R, S = m.translation([3, 0, 0]), m.linear(m.rot_y(rad(90))), m.scaling(2)
corner = m.vec(1, 0, 0)
for name, M in (("T R S", T @ R @ S), ("R T S", R @ T @ S), ("S R T", S @ R @ T)):
    print(name, m.transform_point(M, corner))
```

```text
T R S [ 3.  0. -2.]
R T S [ 0.  0. -5.]
S R T [ 0.  0. -8.]
```

Same three ingredients, three different places. Follow the first by hand: the corner $(1, 0, 0)$ doubles to $(2, 0, 0)$; turning $+90°$ about Y sends +X to −Z, giving $(0, 0, -2)$; moving by 3 gives $(3, 0, -2)$.

#### Local or World? It's Just Which Side You Multiply On

You have a pose $M$ and want to apply an extra rotation $Q$. There are two answers, and both are useful:

- $M\,Q$: rotate about the object's **own** axes, at its own origin. A plane rolling.
- $Q\,M$: rotate about the **world's** axes, at the world's origin. A planet orbiting.

New operation on the right means local; on the left means world. That one sentence resolves most "it rotates the wrong way" tickets.

#### Pivots

Rotations happen about the origin, always. To rotate a door about its hinge, bring the hinge to the origin, rotate, and put it back:

$$
M = T(\mathbf{p})\,R\,T(-\mathbf{p}).
$$

![Two panels. On the left a door rotated about the world origin sweeps away through space at 0, 35 and 70 degrees. On the right it rotates about the hinge at its own edge and simply opens.](figures/pivot.svg)

*Figure 3. The same rotation about two different pivots.*

```python
hinge = m.vec(2, 0, 0)
open_door = m.about_pivot(m.linear(m.rot_y(rad(90))), hinge)
print("hinge stays put:", m.transform_point(open_door, hinge))
print("far edge swings:", m.transform_point(open_door, m.vec(3.2, 0, 0)))
```

```text
hinge stays put: [2. 0. 0.]
far edge swings: [ 2.   0.  -1.2]
```

The same sandwich scales about a corner, mirrors about an arbitrary plane, or orbits a camera around a target. "Move it to the origin, do the simple thing, move it back" may be the most reusable idea in this guide.

> [!TIP]
> **Better: put the origin where the pivot is.** If a modeler places the door's origin on the hinge, or you parent the door to an empty node at the hinge, the sandwich disappears. Artists call it "setting the pivot"; it's the same matrix, baked in once.

> **Try It Yourself (6 mins):** (a) Write the matrix product that scales an object by 3 about the point $(1, 0, 0)$. Where does $(2, 0, 0)$ go? (b) A moon orbits 5 units from a planet at the origin and also spins about its own axis. Write its matrix as a product of one translation and two Y rotations: orbit angle $\alpha$, spin angle $\beta$. (c) Which rotation is the "local" one?

### 9. Hierarchies, Scene Graphs, and Names That Prevent Bugs

#### Parents and Children

A finger is attached to a hand, the hand to a forearm, the forearm to an upper arm. You don't want to recompute the finger's world position every time the shoulder moves; you want to say "the finger is *here relative to the hand*" and let the machine do the rest. That's a **scene graph**: a tree of nodes, each storing its transform relative to its parent.

```mermaid
flowchart TD
    W["World"] --> T["Table"]
    W --> B["Base"]
    B --> TU["Turret (turns about Y)"]
    TU --> S["Shoulder (turns about X)"]
    S --> E["Elbow (turns about X)"]
    E --> WR["Wrist (turns about X)"]
    WR --> F["Fingers"]
    WR -. "after gripping" .-> BL["Block"]
```

*Figure 4. The scene graph of Project Gofer's arm. When the hand grips a block, the block changes parents.*

A node's world matrix is its parent's world matrix times its own local matrix:

$$
M_\text{world} = M_\text{parent's world}\;M_\text{local}.
$$

Unroll it for a finger and you get a chain: $M_\text{base}M_\text{turret}M_\text{shoulder}M_\text{elbow}M_\text{wrist}M_\text{finger}$. Compute parents before children, reuse the results, and the whole tree costs one matrix multiply per node.

#### A Naming Habit Worth More Than Any Formula

Name every matrix **`to_from_from`**: `world_from_hand` takes hand coordinates and gives world coordinates. Now watch products check themselves:

```python
world_from_arm = m.trs([0, 1, 0], m.quat((0, 0, 1), rad(90)))
arm_from_hand = m.translation([0, 2, 0])
world_from_hand = world_from_arm @ arm_from_hand     # arm meets arm: valid
print(m.transform_point(world_from_hand, m.vec(0, 0, 0)))
```

```text
[-2.  1.  0.]
```

The inner names must match, like dominoes: `world_from_arm @ arm_from_hand` gives `world_from_hand`. Write `arm_from_hand @ world_from_arm` and the clash of `hand` against `world` is visible in code review. The inverse just flips the name: `inv(world_from_hand)` is `hand_from_world`. In math notation, this guide writes $M_{W\leftarrow H}$ for the same idea.

Compare that with `modelMatrix`, `transform2` and `finalMat`, which can hide anything.

#### Going Sideways Through the Tree

"Where's the block, as seen by the hand?" Go up from the block to the world, then down into the hand:

$$
M_{H\leftarrow B} = (M_{W\leftarrow H})^{-1}\,M_{W\leftarrow B}.
$$

This is exactly how you **re-parent** an object without it jumping. When Gofer grips a block, the block's local matrix becomes `inv(world_from_hand) @ world_from_block`: same place in the world, new parent, and from then on it moves with the hand. Every "pick up the item" feature in every game is this line. Forgetting it is why picked-up items teleport.

> [!WARNING]
> **Non-uniform scale on a parent is a trap.** If a parent is stretched along one axis and a child is rotated, the child's world matrix contains shear, which can't be stored as translation, rotation and scale (Section 20). Keep non-uniform scale on leaf nodes that hold only geometry, and leave joints and parents at scale 1.

> **Try It Yourself (6 mins):** A car sits at $(10, 0, 0)$, turned $+90°$ about Y. Its headlight is at $(0.5, 0.6, -2)$ in car coordinates (−Z is forward). (a) Find the headlight's world position by hand. (b) A coin is at world $(5, 0, 0)$. Where is it in *car* coordinates, and is it ahead of the car? (c) Check both in Python.

### 10. The View Matrix: Look-At, Derived

#### A Camera Is an Object, Inverted

There's no such thing as moving a camera in the math. A camera has a pose like anything else, `world_from_camera`. To draw, we need every point in *camera* coordinates, so we use its inverse, `camera_from_world`, better known as the **view matrix**. Moving the camera right is indistinguishable from moving the world left.

#### Building the Pose

Given an eye position $\mathbf{e}$, a target and an "up" hint, we need three perpendicular unit axes. Remember that our camera looks down its own $-Z$, so its $+Z$ axis points *backward*, from the target to the eye.

$$
\begin{aligned}
\mathbf{b} &= \operatorname{normalize}(\mathbf{e} - \text{target}) && \text{(back, camera } {+Z}) \\
\mathbf{r} &= \operatorname{normalize}(\text{up}\times\mathbf{b}) && \text{(right, camera } {+X}) \\
\mathbf{u} &= \mathbf{b}\times\mathbf{r} && \text{(true up, camera } {+Y})
\end{aligned}
$$

Check the hands: in a right-handed system $Y\times Z = X$ and $Z\times X = Y$, which are precisely the last two lines. The up *hint* doesn't need to be perpendicular to the view; the second cross product repairs it.

Put those in the columns and you have the camera's pose. Invert it with the rigid shortcut from Section 7 and the axes become *rows*:

$$
V = \begin{pmatrix}
r_x & r_y & r_z & -\mathbf{r}\cdot\mathbf{e} \\
u_x & u_y & u_z & -\mathbf{u}\cdot\mathbf{e} \\
b_x & b_y & b_z & -\mathbf{b}\cdot\mathbf{e} \\
0 & 0 & 0 & 1
\end{pmatrix}
$$

Read a row: "how far right is this point?" is a dot product with the right axis. The view matrix is three dot products and an offset.

#### Worked Example

Eye at $(4, 3, 6)$, looking at $(1, 1, 0)$. Then $\mathbf{e} - \text{target} = (3, 2, 6)$, whose length is exactly 7 (a chosen convenience), so $\mathbf{b} = (3, 2, 6)/7 \approx (0.4286, 0.2857, 0.8571)$. Next, $(0,1,0)\times\mathbf{b} = (0.8571, 0, -0.4286)$, which normalizes to $\mathbf{r}\approx(0.8944, 0, -0.4472)$.

```python
V = m.look_at((4, 3, 6), (1, 1, 0))
print(V)
print("eye    ->", m.transform_point(V, m.vec(4, 3, 6)))
print("target ->", m.transform_point(V, m.vec(1, 1, 0)))
```

```text
[[ 0.8944  0.     -0.4472 -0.8944]
 [-0.1278  0.9583 -0.2556 -0.8305]
 [ 0.4286  0.2857  0.8571 -7.7143]
 [ 0.      0.      0.      1.    ]]
eye    -> [-0.  0.  0.]
target -> [ 0.  0. -7.]
```

The two sanity checks for *any* view matrix are right there: the eye must land on the origin, and the target must land on the negative Z axis at the right distance, 7.

#### Where Look-At Breaks

Look straight up or down and the view direction is parallel to the up hint. The cross product is zero, and normalizing divides by zero. Most code falls back to another hint, as ours does, and then the picture snaps to a different roll as you pass the pole. If you need smooth motion over the top, don't rebuild the pose from scratch each frame: keep the camera's orientation as a quaternion and nudge it.

Also: `look_at` in many engines orients an *object* rather than a camera, and it may aim +Z (Unity) or −Z (Godot) at the target. If your turret aims backward, that's the flip.

> **Try It Yourself (5 mins):** Eye at $(0, 0, 5)$, target at the origin. (a) Write the view matrix without computing anything: what must it be? (b) Now eye at $(5, 0, 0)$, target the origin. What are $\mathbf{b}$, $\mathbf{r}$, $\mathbf{u}$? (c) Where does the world point $(0, 0, -1)$ appear on that camera's screen, left or right?

### 11. Projection Matrices, Derived

#### The Job

The projection matrix takes camera space to **clip space**, where the visible region becomes a standard box after one divide. It has two flavors.

#### Orthographic: Just a Box to a Box

No perspective: used for CAD views, 2D games, and shadow maps for sunlight. You choose a box, left to right $[l, r]$, bottom to top $[b, t]$, and near to far distances $n, f$, and it gets squashed to $x, y\in[-1, 1]$ and depth $\in[0, 1]$. Each axis is an independent "scale and shift." For depth, distance $d = -z$ must map $n \to 0$ and $f\to1$, so depth $= (d - n)/(f - n)$:

$$
P_\text{ortho} = \begin{pmatrix}
\frac{2}{r-l} & 0 & 0 & -\frac{r+l}{r-l} \\
0 & \frac{2}{t-b} & 0 & -\frac{t+b}{t-b} \\
0 & 0 & \frac{-1}{f-n} & \frac{-n}{f-n} \\
0 & 0 & 0 & 1
\end{pmatrix}
$$

#### Perspective: Similar Triangles

A pinhole camera draws a point at height $y$ and distance $d = -z$ at screen height proportional to $y/d$.

![Left: a side view of the camera's viewing wedge, with the eye at the right, near and far planes, and a point P whose ray crosses a plane one unit from the eye at height y over minus z. Right: after the divide the wedge is a box, and planes at equal distances apart bunch up toward the far end.](figures/projection.svg)

*Figure 5. The view frustum becomes a box. Notice how distances 1.5, 2, 3 and 4 (with near = 1 and far = 5) crowd toward depth 1.*

Let $g = 1/\tan(\text{fovy}/2)$. A point at the very top edge of the view has $y/d = \tan(\text{fovy}/2)$, so $g\,y/d$ is exactly 1 there. Horizontally, divide by the aspect ratio $a$ = width/height so that circles stay round:

$$
x_\text{ndc} = \frac{g}{a}\cdot\frac{x}{-z},\qquad y_\text{ndc} = g\cdot\frac{y}{-z}.
$$

A matrix can't divide, but it can put $-z$ in the $w$ slot and let the hardware divide everything by $w$ afterward. That's the entire trick, and it's why the bottom row is $(0, 0, -1, 0)$.

#### The Depth Row

Depth goes through the same divide, so it must have the form $(Az + B)/(-z)$. Two conditions pin it down:

- At $z = -n$: $(-An + B)/n = 0$, so $B = An$.
- At $z = -f$: $(-Af + B)/f = 1$, so $B - Af = f$.

Substitute: $An - Af = f$, giving $A = \dfrac{f}{n-f}$ and $B = \dfrac{nf}{n-f}$.

$$
P = \begin{pmatrix}
\frac{g}{a} & 0 & 0 & 0 \\
0 & g & 0 & 0 \\
0 & 0 & \frac{f}{n-f} & \frac{nf}{n-f} \\
0 & 0 & -1 & 0
\end{pmatrix}
$$

For **OpenGL's** −1-to-1 range the first condition becomes $-1$ instead of 0, and the same two lines of algebra give $A = \dfrac{f+n}{n-f}$ and $B = \dfrac{2fn}{n-f}$. Nothing else changes. Now you can derive any variant you ever meet: a left-handed camera ($w = +z$), Vulkan's flipped Y (negate the second row), or reversed depth (swap the 0 and the 1).

```python
P = m.perspective(rad(60), 16 / 9, 0.1, 100)
G = m.perspective_gl(rad(60), 16 / 9, 0.1, 100)
for d in (0.1, 0.2, 1, 10, 100):
    c, o = P @ [0, 0, -d, 1], G @ [0, 0, -d, 1]
    print(f"distance {d:>5}: depth {c[2] / c[3]:.4f}   OpenGL {o[2] / o[3]:+.4f}")
```

```text
distance   0.1: depth 0.0000   OpenGL -1.0000
distance   0.2: depth 0.5005   OpenGL +0.0010
distance     1: depth 0.9009   OpenGL +0.8018
distance    10: depth 0.9910   OpenGL +0.9820
distance   100: depth 1.0000   OpenGL +1.0000
```

Read that slowly. With near = 0.1 and far = 100, **half of the entire depth range is spent between 0.1 m and 0.2 m**, and everything past 10 m shares the last one percent. Section 14 deals with the consequences.

> [!NOTE]
> **Field of view: vertical or horizontal, degrees or radians?** This guide, glTF and Unity's scripting default use the *vertical* angle. Unreal's camera uses a horizontal one. Convert with $\tan(\text{fovx}/2) = a\,\tan(\text{fovy}/2)$. You can't just multiply the angle by the aspect ratio.

> **Try It Yourself (6 mins):** (a) With fovy = 90° and aspect 1, what's $g$? Where does the camera-space point $(2, 1, -4)$ land in NDC $x$ and $y$? (b) A 16:9 camera has a 60° vertical field of view. What's the horizontal one? (c) Derive $A$ and $B$ for *reversed* depth, 1 at near and 0 at far.

### 12. One Vertex, All the Way to the Screen

#### The Map

Here's the whole journey, with the name of each space:

```mermaid
flowchart TD
    L["Local space"] -- "world_from_local" --> W["World space"]
    W -- "camera_from_world" --> C["Camera (view) space"]
    C -- "projection" --> K["Clip space (x, y, z, w)"]
    K -- "divide by w" --> N["NDC"]
    N -- "viewport" --> S["Pixels + depth"]
```

*Figure 6. Six spaces, five steps. Your vertex shader does the first three; the GPU does the last two for you.*

#### The Vertex

A crate has a corner at $(0.5, 1, 0.5)$ in its own coordinates. The crate is scaled by 2, turned 30° about Y, and moved to $(2, 0, -1)$. The camera is the one from Section 10: eye $(4, 3, 6)$, target $(1, 1, 0)$. The lens is 60° vertical, 16:9, near 0.1, far 100. The window is $1280\times720$.

```python
world_from_local = m.trs([2, 0, -1], m.quat((0, 1, 0), rad(30)), 2)
camera_from_world = m.look_at((4, 3, 6), (1, 1, 0))
clip_from_camera = m.perspective(rad(60), 1280 / 720, 0.1, 100)

p_local = m.vec(0.5, 1, 0.5)
p_world = m.transform_point(world_from_local, p_local)
p_camera = m.transform_point(camera_from_world, p_world)
p_clip = clip_from_camera @ np.append(p_camera, 1)
p_ndc = p_clip[:3] / p_clip[3]
pixel = m.ndc_to_pixel(p_ndc, 1280, 720)
for name in ("p_local", "p_world", "p_camera", "p_clip", "p_ndc", "pixel"):
    print(f"{name:9}", eval(name))
```

```text
p_local   [0.5 1.  0.5]
p_world   [ 3.366  2.    -0.634]
p_camera  [ 2.3998  0.818  -6.2437]
p_clip    [2.338  1.4168 6.1498 6.2437]
p_ndc     [0.3745 0.2269 0.985 ]
pixel     [879.657  278.3079]
```

#### Walk It by Hand

1. **World.** Scaling gives $(1, 2, 1)$. Turning 30° about Y: $x' = 1\cos30° + 1\sin30° = 1.366$ and $z' = -1\sin30° + 1\cos30° = 0.366$. Moving gives $(3.366, 2, -0.634)$.
2. **Camera.** Three dot products with the offset from the eye, $(-0.634, -1, -6.634)$. Against the back axis: $0.4286(-0.634) + 0.2857(-1) + 0.8571(-6.634) \approx -6.244$. Negative Z, so it's in front of the camera, 6.244 m deep.
3. **Clip.** $g = 1/\tan30° = 1.7321$, and $g/a = 0.9743$. So $x = 0.9743\times2.3998 = 2.338$ and $y = 1.7321\times0.818 = 1.4168$. And $w$ is just the depth, $6.2437$.
4. **NDC.** Divide by $w$: $(0.3745, 0.2269, 0.985)$. All inside the box, so the vertex is visible.
5. **Pixels.** $x = (0.3745 + 1)/2\times1280 \approx 879.7$, and flipping Y, $y = (1 - 0.2269)/2\times720\approx278.3$. Right of center, a bit above it.

Do this once with your own numbers and the pipeline stops being mysterious forever.

#### Clip Space Exists for a Reason

Why stop at clip space instead of dividing immediately? Because of points *behind* the camera. They have $w < 0$, and dividing by a negative $w$ flips them to the wrong side of the screen, where they look perfectly plausible. At $w = 0$ you'd divide by zero. So the hardware **clips** first, trimming triangles to the region

$$
-w \le x \le w,\qquad -w \le y \le w,\qquad 0 \le z \le w,
$$

and only then divides. If you ever project points yourself on the CPU, for a health bar floating over an enemy's head, check $w > 0$ first. Skip that check and health bars appear for enemies directly behind the player. It's a rite of passage.

> **Try It Yourself (6 mins):** (a) Take the camera-space point $(0, 1, 5)$, which is *behind* the camera. Push it through `clip_from_camera`, divide by $w$ anyway, and find its NDC $y$. On which half of the screen does it (wrongly) appear? (b) What does the vertex's pixel become if the window is resized to $640\times360$? (c) Which of the six spaces would you use to test "is this enemy within 10 m of the player"?

### 13. Perspective-Correct Interpolation

#### The Problem

A triangle has data at its three corners: colors, normals, texture coordinates. Pixels inside need blended values. The obvious thing is to blend by position on the *screen*. The obvious thing is wrong.

![A checkered floor seen in perspective, drawn twice. On the left, texture coordinates are blended directly in screen space and the checks bend along the diagonal where two triangles meet. On the right they are blended divided by w and the checks recede correctly.](figures/perspective_correct.svg)

*Figure 7. The same two triangles, drawn by this guide's rasterizer. On the left, the seam between them is painfully visible.*

If you remember wobbly textures in mid-1990s console games, you've seen the left picture in the wild: some hardware of that era skipped this step.

#### Why, and the Fix

Halfway across the screen isn't halfway across the surface. The far half of a floor is squeezed into fewer pixels. Perspective divides positions by $w$, so straight-line blending on screen works for anything that has *also* been divided by $w$. For an attribute $A$ with corner values $A_i$ and screen-space weights $\lambda_i$:

$$
A = \frac{\lambda_0 \frac{A_0}{w_0} + \lambda_1\frac{A_1}{w_1} + \lambda_2\frac{A_2}{w_2}}
{\lambda_0\frac{1}{w_0} + \lambda_1\frac{1}{w_1} + \lambda_2\frac{1}{w_2}}.
$$

Blend $A/w$ and $1/w$, both of which *are* linear on screen, then divide one by the other.

#### Worked Example

An edge runs from a point at depth $w = 1$ with $u = 0$ to one at depth $w = 9$ with $u = 1$. At the middle pixel, both weights are 0.5:

$$
u = \frac{0.5\cdot\frac01 + 0.5\cdot\frac19}{0.5\cdot\frac11 + 0.5\cdot\frac19} = \frac{0.0556}{0.5556} = 0.1.
$$

Not 0.5. The middle pixel shows a spot only 10% of the way along, because the near end takes up most of the screen.

GPUs do this automatically. You still need to know it, for three reasons: you'll write a CPU rasterizer in Part 5; you can switch it off per attribute (`noperspective` in GLSL) and may do so by accident; and **NDC depth itself is the exception**. Because $z_\text{ndc} = -A + B/w$ is already of the form "constant plus something over $w$," it *is* linear on screen. That's why z-buffers can be interpolated cheaply, and it's the real reason depth isn't stored as plain distance.

> **Try It Yourself (4 mins):** (a) Same edge, but $w = 2$ and $w = 6$. What's $u$ at the middle pixel? (b) What if both ends have the same $w$? What does that say about when the naive method is fine? (c) At which screen weight does $u = 0.5$ appear in the worked example?

### 14. Depth Precision and Reversed-Z

#### The Symptom

Two surfaces far away flicker and fight for the same pixels as the camera moves. That's **z-fighting**: the depth buffer can't tell which is closer because both round to the same number.

#### The Cause

From Section 11, depth is $f/(f-n)\cdot(1 - n/d)$ for distance $d$. Its slope is about $n/d^2$. So a small step in stored depth, $\Delta z$, covers a world distance of roughly

$$
\Delta d \approx \frac{d^2}{n}\,\Delta z.
$$

Two lessons are hiding there. Error grows with the **square** of distance. And it's inversely proportional to the **near** plane: moving near from 1 cm to 10 cm makes everything ten times better, while pulling *far* in from 10 km to 1 km changes almost nothing. When someone reports z-fighting, look at the near plane first.

#### The Fix That's Almost Free

Floating-point numbers are densest near zero. Standard depth puts far-away things near 1, where floats are coarse, *and* the $1/d$ curve crowds them there: two problems stacked. **Reversed-Z** maps near to 1 and far to 0, so the float's extra density near zero lands exactly where the curve is starving. The two effects nearly cancel.

![Log-log plot of the smallest distinguishable gap against distance from 0.1 to 10,000 meters. Standard depth, both 32-bit float and 24-bit integer, climbs steeply and crosses 1 millimeter near 40 meters. Reversed-Z with 32-bit float climbs gently in a sawtooth and stays below 1 millimeter all the way.](figures/depth.svg)

*Figure 8. Depth-buffer resolution with near = 0.1 m and far = 10 km. A float buffer without reversing is no better than a 24-bit integer one.*

```python
def gap(dist, near, reversed_z):
    """World distance between neighboring 32-bit depth values (far plane at infinity)."""
    z = near / dist if reversed_z else 1 - near / dist
    return float(np.spacing(np.float32(z))) * dist ** 2 / near

for d in (10, 100, 1000, 10000):
    print(f"{d:>6} m   standard {gap(d, 0.1, False):10.6f} m   reversed {gap(d, 0.1, True):10.6f} m")
```

```text
    10 m   standard   0.000060 m   reversed   0.000001 m
   100 m   standard   0.005960 m   reversed   0.000012 m
  1000 m   standard   0.596046 m   reversed   0.000073 m
 10000 m   standard  59.604645 m   reversed   0.000909 m
```

At 1 km, standard depth can't separate surfaces 60 cm apart. Reversed-Z separates them to well under a millimeter. (These are the storage limits; the arithmetic that computes the depth adds a bit of its own error in both cases.)

Reversing also makes an **infinite far plane** painless. Let $f\to\infty$ in the reversed matrix and the depth row becomes just $(0, 0, 0, n)$:

$$
P_\text{rev} = \begin{pmatrix}
\frac{g}{a} & 0 & 0 & 0 \\
0 & g & 0 & 0 \\
0 & 0 & 0 & n \\
0 & 0 & -1 & 0
\end{pmatrix},
\qquad \text{depth} = \frac{n}{d}.
$$

#### The Checklist for Switching

Reversed-Z is a five-part change. Skip one and you get a blank screen, garbled depth, or no benefit at all:

1. The projection matrix (above).
2. A **floating-point** depth buffer. With an integer buffer you gain essentially nothing.
3. **Clear depth to 0,** not 1.
4. Flip the depth test from *less* to **greater**.
5. A 0-to-1 depth range. On OpenGL that means `glClipControl`; with the −1-to-1 range, the remapping throws the benefit away.

Then hunt down shaders that assume "bigger means farther": shadow bias, fog, soft particles, screen-space effects. Unity uses reversed depth on Direct3D, Metal and Vulkan (but not on OpenGL ES or WebGL). Godot switched in version 4.3 and broke a fair number of community shaders, for exactly this reason. Unreal uses it too.

> **Try It Yourself (6 mins):** (a) Your game has near = 0.01, far = 1000, and z-fighting at 50 m. By what factor does raising near to 0.1 improve things? What about lowering far to 200? (b) With reversed infinite depth and near = 0.1, what distance has depth 0.5? Depth 0.001? (c) A shader reads reversed infinite depth $z$. Write the formula for distance.

## Part 3: Rotation, Done Properly

### 15. Rotation Matrices, Axis–Angle and Rodrigues' Formula

#### Four Costumes, One Rotation

A 3D rotation has exactly three degrees of freedom. There are four common ways to write one down, and each is good at something different:

| Form | Numbers | Great at | Bad at |
| :--- | :--- | :--- | :--- |
| **Matrix** | 9 | Transforming many points; reading off axes | Storage; drifting out of shape |
| **Euler angles** | 3 | Human input; limited joints; sliders | Composing; blending; gimbal lock |
| **Axis–angle** | 3–4 | Intuition; angular velocity; physics | Composing |
| **Quaternion** | 4 | Composing; blending; storage | Reading by eye |

The professional pattern: **humans type Euler angles, the engine stores quaternions, the GPU gets matrices**, and axis–angle is how you create and reason about them.

#### What Makes a Matrix a Rotation

Its columns are unit length and mutually perpendicular ($R^\mathsf{T}R = I$), and its determinant is $+1$ (no mirror). The three basic ones, right-handed:

$$
R_x = \begin{pmatrix}1&0&0\\0&c&-s\\0&s&c\end{pmatrix},\quad
R_y = \begin{pmatrix}c&0&s\\0&1&0\\-s&0&c\end{pmatrix},\quad
R_z = \begin{pmatrix}c&-s&0\\s&c&0\\0&0&1\end{pmatrix}
$$

with $c = \cos\theta$, $s = \sin\theta$. $R_y$'s signs look swapped, and they're supposed to be. A memory aid: positive rotation cycles $X\to Y\to Z\to X$. So $R_z$ carries X toward Y, $R_x$ carries Y toward Z, and $R_y$ carries **Z toward X**.

#### Rodrigues' Formula: Any Axis at All

To rotate $\mathbf{v}$ about a unit axis $\mathbf{k}$ by $\theta$, split $\mathbf{v}$ into the part along the axis, which doesn't move, and the part perpendicular to it, which goes around a circle. The circle's two directions are the perpendicular part itself and $\mathbf{k}\times\mathbf{v}$. Add it up:

$$
\mathbf{v}' = \mathbf{v}\cos\theta + (\mathbf{k}\times\mathbf{v})\sin\theta + \mathbf{k}(\mathbf{k}\cdot\mathbf{v})(1-\cos\theta).
$$

As a matrix, using $K$, the matrix that performs "cross with $\mathbf{k}$":

$$
R = I + \sin\theta\,K + (1-\cos\theta)K^2,\qquad
K = \begin{pmatrix}0&-k_z&k_y\\k_z&0&-k_x\\-k_y&k_x&0\end{pmatrix}.
$$

**Worked example.** Rotate 120° about the diagonal $(1,1,1)$. Looking down that diagonal at a cube, the three axes are spread 120° apart, so the rotation should just shuffle them: X to Y, Y to Z, Z to X.

```python
R = m.rot_axis((1, 1, 1), rad(120))
print(np.round(R).astype(int))
print("off from exact by", f"{np.abs(R - np.round(R)).max():.0e}")
```

```text
[[0 0 1]
 [1 0 0]
 [0 1 0]]
off from exact by 2e-16
```

Going the other way, the angle hides in the trace (the sum of the diagonal): $\text{trace}(R) = 1 + 2\cos\theta$. Here the trace is 0, so $\cos\theta = -\tfrac12$ and $\theta = 120°$. The axis is the direction the matrix leaves alone.

> **Try It Yourself (6 mins):** (a) Use Rodrigues' vector formula by hand to rotate $(1, 0, 0)$ by 90° about $(0, 0, 1)$. (b) What's the rotation angle of a matrix whose trace is $-1$? What about 3? (c) What's the matrix for a 180° turn about $(1, 1, 0)/\sqrt2$? Describe what it does to the X and Y axes.

### 16. Euler Angles and Gimbal Lock

#### Three Angles and a Hidden Agreement

Yaw, pitch and roll: turn left or right, look up or down, tilt your head. Everyone understands them, which is why every inspector panel shows them. The trouble is that "yaw 30, pitch 20, roll 10" is **meaningless until you add an order**, because rotations don't commute.

Our `euler_yxz_to_matrix` uses the order most games want for cameras and characters:

$$
R = R_y(\text{yaw})\,R_x(\text{pitch})\,R_z(\text{roll}).
$$

You can read that product two ways, and *both are correct*:

- **Right to left, about fixed world axes** ("extrinsic"): roll about world Z, then pitch about world X, then yaw about world Y.
- **Left to right, about the object's own moving axes** ("intrinsic"): yaw first, then pitch about the already-turned X, then roll about the resulting Z.

That's why two documents can describe the same rotation as "ZXY" and "YXZ" and both be telling the truth. Compare how real tools label theirs:

| Tool | What it says | As a matrix product |
| :--- | :--- | :--- |
| Unity, `Quaternion.Euler` | Applied Z, then X, then Y | $R_yR_xR_z$ (same as ours) |
| Godot, default `YXZ` | Intrinsic Y, then X, then Z | $R_yR_xR_z$ (same as ours) |
| Blender, `XYZ` mode | X, then Y, then Z about fixed axes | $R_zR_yR_x$ |
| three.js, `'XYZ'` | X, then Y, then Z about *local* axes | $R_xR_yR_z$ |

Look at the last two rows. **Same label, opposite product.** Copy three angles from Blender to three.js, both set to "XYZ," and you get the wrong pose. (And Unity's numbers also live in a left-handed world.) The safe way to move a rotation between tools is as a matrix or a quaternion, never as three angles.

#### Gimbal Lock

Pitch the camera straight up, 90°. Now yaw and roll both spin the picture about the same vertical line. You have three knobs and only two different effects: one degree of freedom has vanished.

![Two diagrams of three nested rings with yaw, pitch and roll axes. At a pitch of 25 degrees the three axes point in different directions. At a pitch of 90 degrees the roll axis points straight down, along the same line as the yaw axis.](figures/gimbal_lock.svg)

*Figure 9. Gimbal lock. Each ring turns about the axis drawn in the same line style.*

You can see it in the algebra. At pitch 90°, $R_z(\text{roll})$ on the inside acts exactly like $R_y(-\text{roll})$ on the outside, so the product depends only on yaw minus roll:

```python
A = m.euler_yxz_to_matrix(rad(50), rad(90), rad(20))
B = m.euler_yxz_to_matrix(rad(30), rad(90), rad(0))
print(np.allclose(A, B))
print("angles recovered from A:", np.degrees(m.matrix_to_euler_yxz(A)))
```

```text
True
angles recovered from A: [30. 90.  0.]
```

Different angles, same rotation; only the difference, 30°, survived. The name comes from hardware: gyroscope platforms in real gimbal rings. Apollo's guidance platform had three gimbals, not four, so the crews had to steer around the danger zone, with a computer warning light when they got close.

What gimbal lock is *not*: the object isn't stuck, and nothing is broken about rotations. It's a flaw in the **three-angle map** of them, like the North Pole on a flat map, where every longitude is the same place. Any three-angle scheme has it somewhere.

What it looks like in practice: an animation curve that spins 180° in one frame near vertical, or a controller that twitches when you look straight up.

#### When Euler Angles Are Fine

- **A first-person camera.** Store yaw and pitch as two plain numbers, clamp pitch to ±89°, build the rotation fresh each frame. Simple, robust, and no roll creeps in.
- **Hinges.** A door or an elbow has one angle. Use one angle.
- **Human input and display.** Convert at the edge of the program.

What isn't fine: adding angles frame by frame to combine rotations, blending two poses angle by angle, or reading angles back from a matrix and expecting your original numbers.

> **Try It Yourself (6 mins):** (a) Using `m.rot_x` and `m.rot_z`, compute $R_x(90°)R_z(90°)$ and $R_z(90°)R_x(90°)$. Where does each send $(1, 0, 0)$? (b) Show numerically that yaw 0°, pitch 180°, roll 0° is the same rotation as yaw 180°, pitch 0°, roll 180°. (c) What does (b) say about comparing orientations by comparing Euler angles?

### 17. Quaternions, Part 1: What They Are

#### Start in 2D

You may know that multiplying by the complex number $\cos\theta + i\sin\theta$ rotates the plane by $\theta$. Two numbers, no matrix, and combining rotations is just multiplying. A **quaternion** is the 3D version. It needs *three* imaginary units, one for each axis:

$$
q = w + xi + yj + zk,\qquad i^2 = j^2 = k^2 = ijk = -1.
$$

From that one line: $ij = k$, $jk = i$, $ki = j$, and swapping any pair flips the sign ($ji = -k$). They cycle like the cross product because the cross product was *extracted* from them.

#### The Only Recipe You Need

To rotate by angle $\theta$ about unit axis $\mathbf{k}$:

$$
q = \left(\cos\tfrac\theta2,\ \mathbf{k}\sin\tfrac\theta2\right).
$$

Read any quaternion backward the same way: the vector part $(x, y, z)$ **points along the axis**, and $w$ is the cosine of **half** the angle. So $(1, 0, 0, 0)$ is no rotation at all. $(0, 0, 1, 0)$ has $w = 0$, half-angle 90°: a 180° turn about Y. And $(0.7071, 0, 0.7071, 0)$ is 90° about Y. With four landmarks you can eyeball the rest:

| $w$ | Rotation angle |
| :--- | :--- |
| 1 | 0° |
| 0.924 | 45° |
| 0.707 | 90° |
| 0.5 | 120° |
| 0 | 180° |

Every rotation quaternion has length 1: $w^2 + x^2 + y^2 + z^2 = 1$.

#### Multiplying: Rotations in a Row

$$
\begin{aligned}
w &= a_w b_w - \mathbf{a}\cdot\mathbf{b} \\
\mathbf{v} &= a_w\mathbf{b} + b_w\mathbf{a} + \mathbf{a}\times\mathbf{b}
\end{aligned}
$$

where $\mathbf{a}$ and $\mathbf{b}$ are the vector parts. There are the dot and cross products, hiding in plain sight. The order works like our matrices: $q = ab$ means **$b$ first, then $a$**.

**Worked example.** First turn 90° about Z, then 90° about X. With $h = \tfrac{\sqrt2}{2}$: $a = (h, h, 0, 0)$ for X, and $b = (h, 0, 0, h)$ for Z. The scalar part is $h\cdot h - 0 = 0.5$. The vector part is $h(0,0,h) + h(h,0,0) + (h,0,0)\times(0,0,h)$. The cross product is $(0, -h^2, 0)$, so $\mathbf{v} = (0.5, -0.5, 0.5)$.

```python
turn_z = m.quat((0, 0, 1), rad(90))
turn_x = m.quat((1, 0, 0), rad(90))
q = m.quat_mul(turn_x, turn_z)                   # Z first, then X
print("q =", q)
axis, angle = m.quat_to_axis_angle(q)
print("one turn of", round(np.degrees(angle), 3), "degrees about", axis)
print("X axis goes to", m.quat_rotate(q, m.vec(1, 0, 0)))
```

```text
q = [ 0.5  0.5 -0.5  0.5]
one turn of 120.0 degrees about [ 0.5774 -0.5774  0.5774]
X axis goes to [0. 0. 1.]
```

Two 90° turns combine into one 120° turn about a diagonal: Euler's theorem from Section 1, computed. Check the last line by hand: about Z, X goes to Y; about X, Y goes to Z.

#### Rotating a Vector, and Why the Half-Angle

To rotate a vector, wrap it as a quaternion with $w = 0$ and sandwich it:

$$
\mathbf{v}' = q\,\mathbf{v}\,q^*,\qquad q^* = (w, -x, -y, -z).
$$

The **conjugate** $q^*$ is the inverse of a unit quaternion: same axis, opposite angle. The one-sided product $q\mathbf{v}$ would generally leak into the fourth dimension; multiplying by $q^*$ on the other side cancels the leak and applies the turn a second time. Two turns by half the angle make the whole. *That's* where the half-angle comes from.

Nobody computes the sandwich literally. Expanding it gives a version with two cross products, which is what `quat_rotate` does:

$$
\mathbf{t} = 2\,(\mathbf{q}_v\times\mathbf{v}),\qquad \mathbf{v}' = \mathbf{v} + w\,\mathbf{t} + \mathbf{q}_v\times\mathbf{t}.
$$

> [!NOTE]
> **You don't have to visualize four dimensions.** You need: axis times sine of half the angle, multiply right to left, conjugate to undo, keep it length 1. People ship games for decades on those four facts.

> **Try It Yourself (7 mins):** (a) Write the quaternion for 60° about X. (b) What rotation is $(0.866, 0, -0.5, 0)$? (c) By hand, square $q = (h, 0, h, 0)$ with the product rule. What rotation did you get, and does it make sense? (d) What's $q\,q^*$ for any unit quaternion?

### 18. Quaternions, Part 2: Double Cover, Conversions and Classic Bugs

#### Double Cover: Every Rotation Has Two Names

Add 360° to the angle. The rotation is unchanged, but the half-angle moves by 180°, which flips the sign of every component. So **$q$ and $-q$ are the same rotation**. You can see it in the sandwich, where the two minus signs cancel.

This isn't a defect, but it causes two of the most common quaternion bugs:

- **Comparing.** `q1 == q2` can be false for identical rotations. Compare with $|q_1\cdot q_2|\approx1$. The angle between two orientations is $2\arccos|q_1\cdot q_2|$.
- **Blending.** Going from $a$ to $b$ and from $a$ to $-b$ are different roads to the same place: one short, one long. If $a\cdot b < 0$, negate one of them first (Section 19).

#### Quaternion to Matrix

$$
R = \begin{pmatrix}
1-2(y^2+z^2) & 2(xy - wz) & 2(xz+wy) \\
2(xy+wz) & 1-2(x^2+z^2) & 2(yz-wx) \\
2(xz-wy) & 2(yz+wx) & 1-2(x^2+y^2)
\end{pmatrix}
$$

Only products of pairs appear, so flipping every sign changes nothing: double cover again. This formula assumes a **unit** quaternion. Feed it one of length 1.1 and you get an object that's subtly scaled and skewed.

Use matrices to transform many points and quaternions to combine and store. Rotating one vector with `quat_rotate` takes fewer steps than building the matrix, but for a thousand vertices you build the matrix once.

#### Matrix to Quaternion

The off-diagonal differences give the vector part: for instance, $R_{21} - R_{12} = 4wx$ (counting rows and columns from 0). The naive recipe finds $w$ from the trace and divides by it, which explodes near 180°, where $w\approx0$. The robust version works out which of the four components is **largest** and divides by that one. It can never be smaller than $\tfrac12$, so you never divide by anything tiny. See `quat_from_matrix` in `pe3d.py`; it's twelve lines.

One more rule: the input must be a pure rotation. Strip scale first (Section 20), and check the determinant is positive. A mirror has no quaternion.

```python
half_turn = m.quat_to_matrix(m.quat((1, 1, 0), rad(180)))
print("trace + 1 =", round(np.trace(half_turn) + 1, 12))       # naive method divides by this's root
print("robust    :", m.quat_from_matrix(half_turn))
```

```text
trace + 1 = 0.0
robust    : [0.     0.7071 0.7071 0.    ]
```

#### W First or W Last?

The most boring bug in 3D, and one of the most common. Verified December 2026:

| Order | Used by |
| :--- | :--- |
| **$(w, x, y, z)$** | This guide, Blender's `mathutils.Quaternion`, the default GLM constructor, Eigen's constructor |
| **$(x, y, z, w)$** | glTF, Unity, Unreal, Godot, three.js, SciPy (unless you pass `scalar_first=True`), and Eigen's *internal storage* |

Yes, Eigen is in both rows: you construct with $w$ first and read memory with $w$ last.

The tell: an object that should be unrotated is upside down or turned 180°. The identity $(1,0,0,0)$, misread as $(x,y,z,w)$, has $x = 1$ and $w = 0$: a half-turn about X.

#### The Classic Bug List

| Symptom | Likely cause |
| :--- | :--- |
| Everything is flipped 180° | $w$ first/last mix-up |
| Rotation is exactly twice, or half, what you wanted | Forgot the half-angle, or applied it twice |
| Object slowly swells, shrinks or skews | Quaternion isn't normalized |
| Turns the long way round during a blend | Missing the $a\cdot b<0$ check |
| Rotates about the world's axes instead of its own, or vice versa | Multiplied on the wrong side |
| Spins the wrong way after import | Handedness conversion skipped |
| Barely rotates, or tumbles wildly | Degrees passed where radians were expected |
| Blending Euler angles made from quaternions looks insane | Don't: blend the quaternions |

**Handedness conversion for quaternions:** mirroring Z (our world to Unity's) keeps $w$ and $z$ and flips the signs of $x$ and $y$: $(w, x, y, z)\to(w, -x, -y, z)$. It's the $CRC^{-1}$ sandwich from Section 4 in quaternion clothes.

> **Try It Yourself (6 mins):** (a) What rotation does $(-0.7071, 0, 0, -0.7071)$ represent? Find its more familiar twin. (b) A file stores `[0, 0.7071, 0, 0.7071]`. Interpret it as glTF would, then (wrongly) as $w$-first. (c) Two quaternions have a dot product of $-0.966$. How far apart are the orientations?

### 19. Blending Rotations: Slerp and Nlerp

#### The Goal

You have orientation $a$ now and $b$ in one second. What about in between? Blending matrices element by element makes the object shrink and shear mid-turn. Blending Euler angles wanders. Quaternions do it cleanly.

Unit quaternions live on the surface of a sphere (in 4D, but picture an ordinary one). Going from $a$ to $b$ means walking along the surface.

- **Nlerp** (normalized lerp): cut a straight tunnel through the sphere, then push each point back out to the surface. Cheap.
- **Slerp** (spherical lerp): walk the great circle at constant speed. Exact.

$$
\text{slerp}(a, b, t) = \frac{\sin((1-t)\Omega)}{\sin\Omega}\,a + \frac{\sin(t\Omega)}{\sin\Omega}\,b,\qquad \cos\Omega = a\cdot b.
$$

![Left: an arc from a to b. Blue dots for slerp are evenly spaced; hollow orange squares for nlerp, projected out from a straight chord, bunch up near the ends. Right: slerp's turning speed is a flat line at 160 degrees per unit time, while nlerp's dips to about 113 at the ends and peaks near 192 in the middle.](figures/slerp.svg)

*Figure 10. Blending across a 160° turn. Both follow the same path; only the pacing differs.*

#### They Take the Same Road

That caption is the most useful thing in this section. Nlerp and slerp pass through **exactly the same orientations**. Nlerp just runs a bit slow at the ends and fast in the middle. How big is the lag?

```python
a = m.QUAT_IDENTITY
ts = np.linspace(0, 1, 1001)
for turn in (30, 60, 90, 120, 180):
    b = m.quat((0, 1, 0), rad(turn))
    nl = np.array([2 * np.degrees(np.arctan2(q[2], q[0])) for q in (m.nlerp(a, b, t) for t in ts)])
    print(f"{turn:>3} degree turn: nlerp is off by at most {np.abs(nl - turn * ts).max():.2f} degrees")
```

```text
 30 degree turn: nlerp is off by at most 0.03 degrees
 60 degree turn: nlerp is off by at most 0.27 degrees
 90 degree turn: nlerp is off by at most 0.92 degrees
120 degree turn: nlerp is off by at most 2.23 degrees
180 degree turn: nlerp is off by at most 8.15 degrees
```

Between two animation keyframes a few degrees apart, the difference is invisible. So the practical advice:

- **Nlerp** for blending many animations, for skinning, and for short steps. It also extends to a weighted average of several rotations, which slerp doesn't do naturally.
- **Slerp** for long, visible turns where constant speed matters: a camera move, a turret, a robot joint.

#### The Two Lines Everyone Forgets

```python
def slerp(a, b, t):
    d = a @ b
    if d < 0:                      # 1. double cover: take the short way
        b, d = -b, -d
    if d > 0.9995:                 # 2. nearly equal: sin(omega) is about 0
        return m.nlerp(a, b, t)
    omega = np.arccos(d)
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)

start, end = m.quat((0, 1, 0), rad(10)), -m.quat((0, 1, 0), rad(50))     # note the minus
mid = slerp(start, end, 0.5)
print("halfway from 10 to 50 degrees:", round(np.degrees(m.quat_to_axis_angle(mid)[1]), 3))
```

```text
halfway from 10 to 50 degrees: 30.0
```

Without the first `if`, that blend would have gone 320° the other way around.

#### Easing and Chasing

For natural motion, feed slerp an eased $t$, such as **smoothstep**, $t^2(3-2t)$, which starts and ends at zero speed. For "smoothly follow a moving target," a popular one-liner is `q = slerp(q, target, 0.1)` every frame. It works, but it runs faster at higher frame rates. The frame-rate-independent version uses $t = 1 - e^{-k\,\Delta t}$, where $k$ says how eager the chase is.

For a smooth path through *many* orientations, chained slerps have sudden changes of direction at each key, just as straight line segments do. The spline-like cure is called **squad**; many animation systems instead store enough keys that nobody notices.

> **Try It Yourself (6 mins):** (a) By hand, what's slerp from the identity to 90° about Y at $t = \tfrac13$, as an axis and angle? As a quaternion? (b) An object must turn from yaw 350° to yaw 10°. What does lerping the *angle* do at $t = 0.5$, and what does slerp do? (c) With $k = 5$ per second, how much of the gap closes in one frame at 60 fps? At 30 fps? Check that two 60 fps frames equal one 30 fps frame.

### 20. Taking Matrices Apart: Decomposition, Shear and Drift

#### Matrix In, TRS Out

Files, physics engines and gizmos often hand you a finished matrix, and you want translation, rotation and scale back. For a clean $TRS$ matrix it's easy, because of what the columns mean:

1. **Translation** is the last column.
2. **Scale** is the length of each of the first three columns.
3. **Rotation** is what's left after dividing each column by its length.

With one wrinkle. If the determinant is negative, a mirror is hiding in there, and it can't live in the rotation. Put the minus sign on one scale axis (we use X). You can't recover *which* axis was originally negative: scale $(-1, 1, 1)$ and scale $(1, -1, 1)$ with a 180° turn about Z are the same matrix. So don't be alarmed when a round trip through an engine returns different numbers that look identical on screen.

```python
M = m.trs([1, 2, 3], m.quat((0, 1, 0), rad(40)), [2, -1, 0.5])       # Y is mirrored
t, R, s, shear = m.decompose_trs(M)
print("t", t, " s", s, " shear", round(shear, 6))
rebuilt = m.translation(t) @ m.linear(R) @ m.scaling(s)
print("rebuilt matches:", np.allclose(rebuilt, M))
```

```text
t [1. 2. 3.]  s [-2.   1.   0.5]  shear 0.0
rebuilt matches: True
```

The minus sign moved from Y to X, the rotation changed to compensate, and the product is the same.

#### Shear: The Thing TRS Can't Say

Take a parent scaled by $(2, 1, 1)$ and a child rotated 45° about Z. The child's world matrix is $S\,R$, *not* $R\,S$:

```python
world = m.scaling([2, 1, 1]) @ m.linear(m.rot_z(rad(45)))
print(world[:3, :3])
t, R, s, shear = m.decompose_trs(world)
print("scale", s, " cosine between axes:", round(shear, 4))
print("TRS can rebuild it:", np.allclose(m.linear(R) @ m.scaling(s), world))
```

```text
[[ 1.4142 -1.4142  0.    ]
 [ 0.7071  0.7071  0.    ]
 [ 0.      0.      1.    ]]
scale [1.5811 1.5811 1.    ]  cosine between axes: 0.6
TRS can rebuild it: False
```

The child's X and Y axes are no longer perpendicular (a cosine of $-0.6$, about 127° apart, or 53° if you flip one; our function reports the absolute value). **No combination of translation, rotation and scale can represent that.** Engines cope differently: Unity calls its best guess `lossyScale`, with commendable honesty, and glTF simply forbids a node's own matrix from containing shear. The fix is structural: no non-uniform scale above anything that rotates.

If you truly need to split an arbitrary matrix, the tool is the **polar decomposition**, $M = RP$, where $R$ is the nearest rotation and $P$ is a symmetric stretch. The SVD gives it to you (the Linear Algebra guide's Section 26).

#### Drift, and Putting Rotations Back in Shape

Multiply thousands of rotation matrices and rounding errors build up until the columns aren't quite perpendicular. Two repairs:

- **Gram–Schmidt** (`orthonormalize`): normalize X, remove X's part from Y and normalize, cross for Z. Fast, but it trusts X completely and dumps the error on the others.
- **Nearest rotation via SVD** (`nearest_rotation`): spreads the correction fairly. Slower; use it for calibration and measured data.

With quaternions, the repair is one division by the length. That's a big part of why engines store them.

> **Try It Yourself (6 mins):** (a) A matrix has columns $(0, 3, 0)$, $(-3, 0, 0)$, $(0, 0, 3)$ and translation $(7, 0, 0)$. Decompose it by hand. (b) Columns $(1,0,0)$, $(0,1,0)$, $(0,0,-1)$: what's the determinant? Can a rotation do this? What does our decomposition report for scale? (c) Why does *uniform* scale on a parent never cause shear?

### 21. Spinning Things: Angular Velocity and Integration

#### Angular Velocity Is a Vector

A spinning object's **angular velocity** $\boldsymbol\omega$ is a vector: its direction is the axis (right-hand rule) and its length is the speed in radians per second. A point at offset $\mathbf{r}$ from the center moves at $\mathbf{v} = \boldsymbol\omega\times\mathbf{r}$. Unlike rotations themselves, angular velocities *do* add: that's the beauty of working with infinitely small turns.

#### Stepping an Orientation Forward

The derivative of the orientation quaternion, with $\boldsymbol\omega$ in world axes, is

$$
\dot q = \tfrac12\,(0, \boldsymbol\omega)\,q.
$$

(If $\boldsymbol\omega$ is measured in the *body's* axes, as a gyroscope reports it, it goes on the right: $\dot q = \tfrac12\,q\,(0,\boldsymbol\omega)$. Same left-versus-right rule as always.)

You could step it as $q \leftarrow q + \dot q\,\Delta t$ and renormalize. It's fine for small steps, but there's a better way at the same price: over one frame, treat $\boldsymbol\omega$ as constant, build the actual rotation "angle $\|\boldsymbol\omega\|\Delta t$ about $\boldsymbol\omega$," and multiply. For constant spin that's *exact*, whatever the step size.

What you must not do is step the nine numbers of a matrix and hope. Here are all three after ten seconds of spinning at one turn per second, at 60 steps per second:

```python
omega, dt = m.vec(0, 2 * np.pi, 0), 1 / 60
R, q_naive, q_exact = np.eye(3), m.QUAT_IDENTITY, m.QUAT_IDENTITY
for _ in range(600):
    R = R + m.cross_matrix(omega) @ R * dt
    q_naive = m.normalize(q_naive + 0.5 * m.quat_mul(np.append(0, omega), q_naive) * dt)
    q_exact = m.integrate_orientation(q_exact, omega, dt)
print("matrix, naive   : volume grew to", round(np.linalg.det(R), 1), "times")
for name, q in (("quat, naive", q_naive), ("quat, exact step", q_exact)):
    print(f"{name:16}: off by {np.degrees(m.quat_to_axis_angle(q)[1]):.4f} degrees")
```

```text
matrix, naive   : volume grew to 695.0 times
quat, naive     : off by 3.2845 degrees
quat, exact step: off by 0.0000 degrees
```

Ten full turns should end exactly where they started. The naive matrix has inflated enormously. The naive quaternion stays a valid rotation but falls a few degrees behind. The exact step nails it.

#### When Things Tumble

With no torque, a ball spins about a fixed axis forever. A book doesn't. Angular **momentum** $\mathbf{L}$ is what's conserved, and $\boldsymbol\omega$ is computed from it through the body's inertia, which turns along with the body:

$$
\boldsymbol\omega = R\,I^{-1}R^\mathsf{T}\mathbf{L}.
$$

So as the object turns, $\boldsymbol\omega$ wanders, even with no forces at all. That leads to one of the best tricks in physics: spin an object about its *middle* axis and it repeatedly flips over. Try it with a phone (over a bed).

```python
inertia = m.vec(1.0, 2.0, 3.0)                       # three different moments
q, L = m.QUAT_IDENTITY, m.vec(0.01, 2 * 6.0, 0.01)   # spin about the middle axis, plus a nudge
dt, flips, last = 1 / 1000, [], 1

def omega_of(q):
    return m.quat_rotate(q, m.quat_rotate(m.quat_conj(q), L) / inertia)

for step in range(8000):
    half = m.integrate_orientation(q, omega_of(q), dt / 2)          # midpoint method
    q = m.integrate_orientation(q, omega_of(half), dt)
    up = np.sign(m.quat_rotate(q, m.vec(0, 1, 0))[1])
    if up != last:
        flips.append(round((step + 1) * dt, 2))
        last = up
print("body turns over at t =", flips, "seconds")
```

```text
body turns over at t = [2.5, 7.09] seconds
```

Nothing pushed it. The flips come out of four lines of quaternion stepping. (*The "Pro Enough" Guide to Physics* covers momentum and inertia; *Differential Equations* covers why the midpoint method beats the obvious one.)

> **Try It Yourself (6 mins):** (a) A wheel turns at 300 rpm about its axle, the X axis. Write $\boldsymbol\omega$. How fast does a point 0.3 m from the axle move? (b) At 60 fps, how many degrees does it turn per frame? (c) Change the inertia example so it spins about the *largest*-moment axis (put the 12 in the wrong slot on purpose: $L = (0.01, 0.01, 18)$) and track the Z axis. Does it still flip?

## Part 4: The Geometry Toolbox

### 22. Rays, Planes and Distances

#### The Ray

A **ray** is a starting point and a direction: $\mathbf{p}(t) = \mathbf{o} + t\,\mathbf{d}$, with $t \ge 0$. If $\mathbf{d}$ has length 1, then $t$ is a distance. Mouse picking, bullets, line-of-sight, "is the character standing on the floor?", and every pixel of a ray-traced image are the same question: *what's the smallest $t$ at which this ray touches something?*

The recipe never changes. Write the shape as an equation, substitute $\mathbf{o} + t\mathbf{d}$, solve for $t$, throw away negative answers, keep the smallest.

#### The Plane

A plane is every point $\mathbf{p}$ with $\mathbf{n}\cdot\mathbf{p} + d = 0$, where $\mathbf{n}$ is its unit normal and $d = -\mathbf{n}\cdot(\text{any point on it})$. That expression does more than define the plane; it *measures*:

$$
\text{signed distance} = \mathbf{n}\cdot\mathbf{p} + d.
$$

Positive means in front (the side the normal points to), negative behind. This one line does collision with floors, portal and trigger checks, frustum culling (Section 25) and clipping.

> [!CAUTION]
> **Half the world writes $\mathbf{n}\cdot\mathbf{p} = d$ instead,** which flips the sign of $d$. Check which one a library uses before passing it a plane.

**Ray against plane.** Substituting: $\mathbf{n}\cdot\mathbf{o} + t\,\mathbf{n}\cdot\mathbf{d} + d = 0$, so

$$
t = -\frac{\mathbf{n}\cdot\mathbf{o} + d}{\mathbf{n}\cdot\mathbf{d}}.
$$

If the denominator is about zero the ray runs parallel to the plane and never hits.

**Worked example.** From an eye 1.7 m up, looking along $(0, -0.6, -0.8)$, where does your gaze hit the floor? Here $\mathbf{n} = (0,1,0)$ and $d=0$, so $t = -1.7/(-0.6) = 2.833$ m, at $(0, 0, -2.267)$.

```python
o, d = m.vec(0, 1.7, 0), m.vec(0, -0.6, -0.8)
t = m.ray_plane(o, d, m.vec(0, 1, 0), 0.0)
print(round(t, 4), o + t * d)
```

```text
2.8333 [ 0.      0.     -2.2667]
```

#### Distances to Points, Lines and Segments

- **Closest point on a segment** $AB$ to $P$: project onto the line, $t = \frac{(P-A)\cdot(B-A)}{(B-A)\cdot(B-A)}$, then **clamp $t$ to $[0, 1]$**. The clamp is what makes it a segment rather than an endless line.
- **Capsules** (a segment with a radius) are the favorite character collider, because "point inside capsule" is just "distance to segment less than radius."
- **Distance from a point to a ray's line**: $\|(P-\mathbf{o})\times\mathbf{d}\|$ for unit $\mathbf{d}$. Useful for picking thin things, like gizmo handles and wires.

```python
a, b, p = m.vec(0, 0, 0), m.vec(4, 0, 0), m.vec(5, 3, 0)
q = m.closest_on_segment(p, a, b)
print("closest:", q, " distance:", round(m.length(p - q), 4))
```

```text
closest: [4. 0. 0.]  distance: 3.1623
```

Without the clamp you'd have gotten $(5, 0, 0)$, a point that isn't on the segment.

> **Try It Yourself (5 mins):** (a) Find the plane through $(0,2,0)$ with normal $(0,1,0)$. What's the signed distance of $(9, -1, 4)$? (b) A ray starts at $(0,5,0)$ heading in direction $(0,1,0)$. What does `ray_plane` return for the floor, and why? (c) Is $(2, 0.4, 0)$ inside a capsule from $(0,0,0)$ to $(4,0,0)$ with radius 0.5?

### 23. Rays Against Spheres and Boxes

#### The Sphere

Points on a sphere satisfy $\|\mathbf{p} - \mathbf{c}\|^2 = r^2$. Substitute the ray, let $\mathbf{m} = \mathbf{o} - \mathbf{c}$, and with a unit direction you get a quadratic:

$$
t^2 + 2(\mathbf{m}\cdot\mathbf{d})\,t + (\mathbf{m}\cdot\mathbf{m} - r^2) = 0
\;\Longrightarrow\;
t = -b \pm \sqrt{b^2 - (\mathbf{m}\cdot\mathbf{m} - r^2)},\quad b = \mathbf{m}\cdot\mathbf{d}.
$$

Negative under the root: a miss. Two roots: the way in and the way out. If the first is negative but the second isn't, you're *inside* the sphere.

**Worked example.** A ray from $(0, 1, 5)$ along $-Z$ toward a sphere of radius 2 at the origin. $\mathbf{m} = (0, 1, 5)$, $b = -5$, $\mathbf{m}\cdot\mathbf{m} - r^2 = 26 - 4 = 22$. So $t = 5 \pm\sqrt{25 - 22} = 5\pm1.732$: in at 3.268, out at 6.732.

```python
print(round(m.ray_sphere(m.vec(0, 1, 5), m.vec(0, 0, -1), m.vec(0, 0, 0), 2), 4))
```

```text
3.2679
```

A precision note. When the sphere is small and far away, $b^2$ and $\mathbf{m}\cdot\mathbf{m}$ are huge and nearly equal, and subtracting them wipes out the digits you needed. Our `ray_sphere` measures the distance from the sphere's center to the ray directly instead. Same algebra, better arithmetic, and a preview of Section 37.

#### The Box: Slabs

An axis-aligned bounding box (**AABB**) is the overlap of three **slabs**, one between each pair of parallel faces. For each axis, find when the ray enters and leaves that slab:

$$
t_1 = \frac{\text{lo} - o}{d},\qquad t_2 = \frac{\text{hi} - o}{d}.
$$

You're inside the box only while you're inside *all three* slabs. So the entry is the **latest** of the three entries, and the exit is the **earliest** of the three exits. If the entry comes after the exit, you missed.

**Worked example.** Origin $(-3, 0.5, 0)$, direction $(1, 0, 0.2)$ left un-normalized for easy numbers, box from $-1$ to $1$ on every axis. X slab: $t$ from 2 to 4. Y slab: the ray is parallel to it, and $0.5$ is inside, so no limit. Z slab: $t$ from $-5$ to $5$. The latest entry is 2, the earliest exit is 4: a hit at $t = 2$, at $(-1, 0.5, 0.4)$.

AABBs matter because they're the bouncers of 3D. Before testing 50,000 triangles, test the box around them; most rays go home right there. Stack boxes in boxes in a tree and you have a **bounding volume hierarchy** (BVH), which is what ray-tracing hardware walks (*Modern GPU Design* goes there).

**A rotated box** needs no new math. Transform the ray into the box's local space with the inverse matrix, and test against an axis-aligned one:

```python
world_from_box = m.trs([5, 0, 0], m.quat((0, 1, 0), rad(45)))
box_from_world = np.linalg.inv(world_from_box)
o, d = m.vec(0, 0, 0), m.vec(1, 0, 0)
t = m.ray_box(m.transform_point(box_from_world, o), m.transform_vector(box_from_world, d),
              m.vec(-1, -1, -1), m.vec(1, 1, 1))
print("hits the rotated cube's corner at x =", round(t, 4), " expected", round(5 - np.sqrt(2), 4))
```

```text
hits the rotated cube's corner at x = 3.5858  expected 3.5858
```

"Move the problem to the space where it's easy" is the pivot trick again. If you don't renormalize the direction afterward, $t$ stays valid in world space even when the box is scaled. That's worth a comment in your code.

> **Try It Yourself (6 mins):** (a) Ray from $(0,0,10)$ along $-Z$, sphere of radius 1 at $(0, 3, 0)$. Hit or miss? Show the number under the root. (b) Do the slab test by hand for origin $(-3, 0, 0)$, direction $(1, 1, 0)$, same box. (c) What does our `ray_box` return when the origin is inside the box?

### 24. Triangles: Möller–Trumbore and Barycentric Coordinates

#### Barycentric Coordinates: Addresses Inside a Triangle

Any point in a triangle's plane is a weighted mix of its corners:

$$
\mathbf{p} = w_a A + w_b B + w_c C,\qquad w_a + w_b + w_c = 1.
$$

The weights are **barycentric coordinates**. Balance the triangle on a fingertip at $\mathbf{p}$, and they're the masses you'd hang on the corners. They're the hero of this whole subject because they answer two questions at once:

- **Am I inside?** Yes exactly when all three are $\ge 0$.
- **What's the value here?** Blend *anything* stored at the corners (color, normal, UV) with the same weights.

Geometrically, $w_a$ is the area of the small triangle opposite $A$ divided by the whole area. The rasterizer in Section 32 is little more than this sentence.

#### Möller–Trumbore

You could intersect the plane and then compute barycentrics. Möller and Trumbore's 1997 method does it in one go. Write the hit both ways, as ray and as triangle, with $u = w_b$ and $v = w_c$:

$$
\mathbf{o} + t\mathbf{d} = A + u\,(B - A) + v\,(C - A).
$$

Rearranged, that's three equations in the unknowns $t, u, v$:

$$
\begin{pmatrix} -\mathbf{d} & \mathbf{e}_1 & \mathbf{e}_2\end{pmatrix}
\begin{pmatrix} t\\u\\v\end{pmatrix} = \mathbf{s},
\qquad \mathbf{e}_1 = B-A,\ \mathbf{e}_2 = C-A,\ \mathbf{s} = \mathbf{o} - A.
$$

Cramer's rule solves it, and the determinants turn into dot-cross combinations that share work. Let $\mathbf{p} = \mathbf{d}\times\mathbf{e}_2$, $\mathbf{q} = \mathbf{s}\times\mathbf{e}_1$ and $D = \mathbf{e}_1\cdot\mathbf{p}$:

$$
u = \frac{\mathbf{s}\cdot\mathbf{p}}{D},\qquad v = \frac{\mathbf{d}\cdot\mathbf{q}}{D},\qquad t = \frac{\mathbf{e}_2\cdot\mathbf{q}}{D}.
$$

$D$ carries a bonus. It's positive when you see the **front** of the triangle, negative for the back, and near zero when the ray skims along edge-on.

```python
A, B, C = m.vec(0, 0, 0), m.vec(2, 0, 0), m.vec(0, 2, 0)
o, d = m.vec(0.5, 1.0, 3.0), m.vec(0, 0, -1)
t, u, v = m.ray_triangle(o, d, A, B, C)
print("t, u, v =", float(t), float(u), float(v))
print("rebuilt :", (1 - u - v) * A + u * B + v * C)
print("from behind, culled:", m.ray_triangle(m.vec(0.5, 1, -3), m.vec(0, 0, 1), A, B, C, cull=True))
```

```text
t, u, v = 3.0 0.25 0.5
rebuilt : [0.5 1.  0. ]
from behind, culled: None
```

The weights $(0.25, 0.25, 0.5)$ say the hit is nearest to C in influence, and $0.25A + 0.25B + 0.5C = (0.5, 1, 0)$. Correct.

#### Cracks and Edges

What if a ray passes exactly through the edge shared by two triangles? With rounding, both tests might say "just outside" and light leaks through the crack. Rasterizers solve this with strict tie-breaking rules (the *top-left rule*), and careful ray tracers use "watertight" tests. For mouse picking, nobody will ever notice.

> **Try It Yourself (6 mins):** (a) What are the barycentric coordinates of a triangle's centroid? Of the midpoint of edge $AB$? (b) The corners have temperatures 10, 20 and 40 at $A$, $B$, $C$. What's the temperature at the hit point in the code above? (c) A point has weights $(1.2, -0.1, -0.1)$. Where is it, roughly?

### 25. Frustum Culling: Skipping What Nobody Can See

#### Why

The fastest triangle is the one you never send. A typical camera sees a small slice of the world, so engines throw out whole objects before the GPU hears about them. The test must be cheap, so we use bounding spheres or boxes, and it must never discard something visible.

#### Six Planes for Free

The visible region is a **frustum**: a pyramid with its top cut off, bounded by six planes. You could build them with trigonometry, but they're already sitting in your matrix. A point is inside when its clip coordinates satisfy $-w\le x$, which is $x + w \ge 0$. But $x$ is row 0 of the matrix times the point, and $w$ is row 3 times the point. So

$$
(\text{row}_3 + \text{row}_0)\cdot(x, y, z, 1) \ge 0
$$

is a plane, in exactly the form from Section 22. All six, for our 0-to-1 depth:

| Plane | Rows |
| :--- | :--- |
| Left, right | $\text{row}_3 + \text{row}_0$, $\ \text{row}_3 - \text{row}_0$ |
| Bottom, top | $\text{row}_3 + \text{row}_1$, $\ \text{row}_3 - \text{row}_1$ |
| Near, far | $\text{row}_2$, $\ \text{row}_3 - \text{row}_2$ |

This is known as the Gribb–Hartmann method. Normalize each plane by the length of its normal and distances come out in meters. Use the *clip-from-world* matrix and the planes are in world space; use *clip-from-local* and they're in the object's own space. With OpenGL's −1-to-1 depth, near becomes $\text{row}_3 + \text{row}_2$. With reversed infinite depth, near is $\text{row}_3 - \text{row}_2$, and the far plane vanishes: its normal is zero, so skip it rather than dividing by zero.

#### Testing

- **Sphere:** outside if its center is more than one radius behind *any* plane.
- **Box:** with center $\mathbf{c}$ and half-size $\mathbf{h}$, its reach toward a plane is $r = |n_x|h_x + |n_y|h_y + |n_z|h_z$. Then treat it like a sphere of radius $r$.

```python
clip_from_world = m.perspective(rad(60), 16 / 9, 0.1, 100) @ m.look_at((0, 2, 8), (0, 1, 0))
planes = m.frustum_planes(clip_from_world)
rng = np.random.default_rng(1)
centers = rng.uniform([-60, 0, -60], [60, 4, 60], size=(10000, 3))
kept = sum(m.sphere_in_frustum(planes, c, 1.0) for c in centers)
print(f"kept {kept} of 10000 objects")
```

```text
kept 3282 of 10000 objects
```

Two objects in three are gone for a few dot products each. Put the objects in a tree and you can reject whole neighborhoods with one test.

The box test is *conservative*: a big box near a corner of the frustum can fail to be behind any single plane while still being outside. It gets drawn needlessly. That's fine. A culling bug that draws too much costs time; one that draws too little makes objects pop out at the edge of the screen, and players notice.

> [!TIP]
> **To debug culling, freeze it.** Add a key that stops updating the planes while the camera keeps moving. Fly out and look back: you'll see exactly what was kept. Popping at screen edges almost always means the bounds are wrong, typically for animated characters whose arms leave their rest-pose box.

> **Try It Yourself (5 mins):** (a) For a box with half-size $(1, 2, 3)$, what's its reach toward a plane with normal $(0.6, 0.8, 0)$? (b) A sphere of radius 2 has signed distances $5, 1, -1, 3, 9, 40$ to the six planes. Keep it or cull it? (c) Why must you re-extract the planes every frame?

### 26. Tangent Space and Normal Mapping

#### Faking Detail with a Texture

A brick wall can be two flat triangles if the lighting *thinks* there are bricks. A **normal map** stores a direction per texel instead of a color, and the shader lights with that instead of the flat surface normal.

Directions relative to what? If they were world directions, the map would only work on a wall facing one way. So they're stored relative to the surface itself, in **tangent space**: three axes at each point.

- **T (tangent):** along the surface, the way texture $u$ increases.
- **B (bitangent):** along the surface, the way $v$ increases.
- **N (normal):** straight out.

An undisturbed texel is $(0, 0, 1)$, "straight out." Colors run 0 to 1 and directions −1 to 1, so it's stored as $(0.5, 0.5, 1)$, which is why normal maps are that pale blue-violet.

#### Finding T from UVs

Walking along a triangle's edge changes position by $\mathbf{e}$ and texture coordinates by $(\Delta u, \Delta v)$. If T and B are "position change per unit of $u$ and $v$," then

$$
\mathbf{e}_1 = \Delta u_1\mathbf{T} + \Delta v_1\mathbf{B},\qquad
\mathbf{e}_2 = \Delta u_2\mathbf{T} + \Delta v_2\mathbf{B}.
$$

Two equations, two unknowns: invert a $2\times2$ matrix and you get

$$
\mathbf{T} = \frac{\Delta v_2\,\mathbf{e}_1 - \Delta v_1\,\mathbf{e}_2}{\Delta u_1\Delta v_2 - \Delta u_2\Delta v_1}.
$$

In practice each vertex stores N, T and a **sign**, and the shader rebuilds $\mathbf{B} = \text{sign}\cdot(\mathbf{N}\times\mathbf{T})$. The sign is there because artists mirror UVs to reuse texture space, which makes half the model's tangent frames left-handed.

```python
p = np.array([[0, 0, 0], [2, 0, 0], [0, 0, -2]], dtype=float)     # a floor triangle
uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
T, sign = m.triangle_tangent(p, uv)
N = m.normalize(np.cross(p[1] - p[0], p[2] - p[0]))
world_from_tangent = m.tangent_frame(N, T, sign)

texel = np.array([0.75, 0.5, 0.933])                              # a color from the map
n_tangent = m.normalize(texel * 2 - 1)
print("T", T, " N", N, " sign", sign)
print("bumped normal in world space:", m.normalize(world_from_tangent @ n_tangent))
```

```text
T [1. 0. 0.]  N [-0.  1.  0.]  sign 1.0
bumped normal in world space: [0.5   0.866 0.   ]
```

The map said "tilt 30° toward $u$," the floor's $u$ runs along X, so the normal leans 30° toward X.

#### The Three Traps

1. **The green channel.** Some tools bake with +Y up the texture ("OpenGL style") and some with +Y down ("DirectX style"). glTF, Blender, Godot and Unity expect +Y up; Unreal expects +Y down. Get it wrong and bumps become dents when lit from above or below, but look *fine* when lit from the side, so test with a light overhead. The fix is to invert the green channel.
2. **Mismatched tangents.** The map was baked with one tangent calculation and displayed with another, giving faint seams. The industry's peace treaty is **MikkTSpace**, a standard algorithm that glTF specifies and most tools support. Use it on both ends.
3. **sRGB.** A normal map is data, not color. If your engine applies gamma decoding to it, every normal bends. Mark it "linear" or "non-color."

> **Try It Yourself (5 mins):** (a) What direction does the stored color $(0.5, 1.0, 0.5)$ represent? (b) What color stores the direction $(-0.6, 0, 0.8)$? (c) If a triangle's UVs are mirrored (swap $u$ for $-u$ in the example), what happens to T and to the sign?

### 27. Skinning: Moving a Mesh with Bones

#### The Idea

A character is one continuous mesh, bent by a **skeleton**: a hierarchy of joints (Section 9). Each vertex follows one or more joints, with weights that add to 1. A vertex mid-forearm follows the forearm entirely; one at the elbow might go half and half.

#### The Matrix That Does It

Vertices are modeled in a **bind pose**, usually arms out. To carry a vertex along with joint $j$, ask where it sits *relative to that joint* in the bind pose, then put it at the same spot relative to where the joint is *now*:

$$
S_j = M_{W\leftarrow j}^\text{now}\;\left(M_{W\leftarrow j}^\text{bind}\right)^{-1}.
$$

The second factor is the **inverse bind matrix**. It never changes, so it's computed once and stored in the file (glTF calls the list `inverseBindMatrices`). In the bind pose the two cancel and $S_j = I$: nothing moves. That gives you the perfect first test for a skinning system. If the bind pose doesn't look untouched, stop and fix that first.

**Linear blend skinning** (LBS) mixes the matrices by weight:

$$
\mathbf{p}' = \Big(\sum_j w_j S_j\Big)\mathbf{p}.
$$

It's simple and fast, it's what glTF specifies, and it runs in nearly every game. It has one famous flaw.

#### The Candy Wrapper

An average of two rotation matrices isn't a rotation. Average "0°" with "180°" and you get a matrix that flattens everything onto the axis. Twist a wrist and the skin pinches like a candy wrapper; bend an elbow hard and it loses volume.

![Three wireframe tubes. The first is at rest. The second, twisted 170 degrees with linear blend skinning, pinches almost to a point in the middle. The third, twisted the same way with dual quaternion skinning, keeps its radius.](figures/skinning.svg)

*Figure 11. The same tube, the same weights, the same 170° twist, computed by `skin_linear` and `skin_dual_quat`.*

```python
mats = np.array([np.eye(4), m.linear(m.rot_y(rad(170)))])
half = np.array([[0.5, 0.5]])
skin = np.array([[1.0, 0.0, 0.0]])                    # 1 unit from the axis
for name, f in (("linear blend", m.skin_linear), ("dual quaternion", m.skin_dual_quat)):
    p = f(skin, half, mats)[0]
    print(f"{name:16} radius {np.hypot(p[0], p[2]):.4f}")
```

```text
linear blend     radius 0.0872
dual quaternion  radius 1.0000
```

For a 50/50 blend the radius shrinks to $\cos(\theta/2)$, and $\cos85° \approx 0.087$. **Dual quaternion skinning** (Section 38 peeks at what those are) blends rigid motions as rigid motions and keeps the radius. Its price: joints can't scale without extra work, and hard bends can *bulge*. In practice many studios keep LBS and add **twist bones** along the forearm, so no single joint twists very far.

> **Try It Yourself (5 mins):** (a) At what twist does a 50/50 linear blend lose half its radius? (b) A joint's bind pose is a translation of $(0, 1, 0)$; now it's at the same place but rotated 90° about Z. Where does a vertex bound fully to it, at $(0, 2, 0)$, go? (c) A character explodes into spikes the moment it's animated but looks right in the bind pose. Name two suspects.

### 28. Curves, and Frames Along Them

#### Bézier: Lerps of Lerps

Take four points. Lerp between neighbors to get three, lerp those to get two, lerp those to get one. As $t$ goes from 0 to 1, that last point draws a **cubic Bézier curve**. That's De Casteljau's algorithm, and it's the friendliest definition there is. Expanded:

$$
\mathbf{B}(t) = (1-t)^3\mathbf{P}_0 + 3(1-t)^2t\,\mathbf{P}_1 + 3(1-t)t^2\,\mathbf{P}_2 + t^3\,\mathbf{P}_3.
$$

It starts at $\mathbf{P}_0$ heading toward $\mathbf{P}_1$, and arrives at $\mathbf{P}_3$ from the direction of $\mathbf{P}_2$. The middle points are magnets, not stops. Fonts, vector art and animation-curve editors are built on these.

```python
P = np.array([[0, 0, 0], [0, 2, 0], [3, 2, 0], [3, 0, 0]], dtype=float)
print("middle :", m.bezier(P, 0.5))
print("heading:", m.bezier_tangent(P, 0.5))
```

```text
middle : [1.5 1.5 0. ]
heading: [4.5 0.  0. ]
```

By hand, the weights at the middle are $\tfrac18, \tfrac38, \tfrac38, \tfrac18$: $x = \tfrac38\cdot3 + \tfrac18\cdot3 = 1.5$ and $y = \tfrac38\cdot2 + \tfrac38\cdot2 = 1.5$.

#### Which Curve When

| Curve | Passes through its points? | Smoothness between pieces | Good for |
| :--- | :--- | :--- | :--- |
| **Bézier chain** | Every third one | Only if you line up the handles | Drawing tools, hand-shaped paths |
| **Catmull–Rom** | **Yes, all of them** | Direction is continuous | Camera paths, "go through these points" |
| **B-spline** | No, it glides near them | Curvature is continuous too | Very smooth motion, surfaces |

![Left: six control points with three curves. The solid Catmull-Rom curve passes through every point, the dashed B-spline glides near them without touching, and a dotted Bezier uses the first four. Right: the same winding 3D curve twice. Frenet normals swap from below to above the curve as it bends the other way, while rotation-minimizing normals turn gradually.](figures/curves.svg)

*Figure 12. Left: one set of points, three curves. Right: two ways to attach a "side" direction to a curve.*

A **Catmull–Rom** segment from $\mathbf{P}_1$ to $\mathbf{P}_2$ picks its velocity at each point from the neighbors, $(\mathbf{P}_2-\mathbf{P}_0)/2$, so you never touch a handle. The basic "uniform" version can overshoot or loop when points are unevenly spaced; the *centripetal* variant fixes that and is worth looking up when you need it.

#### Constant Speed

$t$ is not distance. Equal steps in $t$ bunch up where the curve is tight. To move at steady speed, sample the curve finely once, add up the lengths of the little chords into a table, and look up "which $t$ gives distance $s$?" by interpolation. This **arc-length table** is a dozen lines and fixes nearly every "my train speeds up in the corners" complaint.

```python
ts = np.linspace(0, 1, 401)
pts = np.array([m.bezier(P, t) for t in ts])
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
print("length:", round(dist[-1], 4))
print("a quarter of the way along is t =", round(np.interp(dist[-1] / 4, dist, ts), 4))
```

```text
length: 4.7575
a quarter of the way along is t = 0.235
```

#### Frames: Which Way Is Up Along a Track?

A roller coaster, a road mesh or a tube needs a full orientation at every point, not just a position. The tangent gives one axis. The textbook **Frenet frame** takes the second from the direction the curve is bending, and it has a bad habit: where the curve straightens out it's undefined, and where the bend reverses it snaps to the other side (Figure 12, right).

The practical answer is a **rotation-minimizing frame**, also called a *parallel transport* or *Bishop* frame: start with any perpendicular direction and carry it along, turning only as much as the tangent forces it to. `rotation_minimizing_frames` uses the **double reflection** method of Wang and colleagues (2008): two mirror flips per step, no trigonometry, and very accurate. On a closed loop, the frame generally comes back rotated from where it began; spread that leftover angle evenly along the loop. For a road or a coaster with a real "up," you then add your own banking on top.

> **Try It Yourself (6 mins):** (a) For $\mathbf{P}_0..\mathbf{P}_3 = 0, 0, 1, 1$ (just numbers), show that the Bézier is $3t^2 - 2t^3$. Where have you seen it? (b) A Catmull–Rom path visits $x = 0, 1, 4, 9$. What's the velocity at the point $x = 4$? What's the position halfway between 1 and 4? (c) Why can't a B-spline be used directly for "the camera must pass exactly through these five spots"?

### 29. Kinematics: From Angles to Hands, and Back

#### Forward: Just the Scene Graph

**Forward kinematics** (FK) asks: given the joint angles, where's the hand? You already know. It's the chain of matrices from Section 9. One answer, always, instantly.

**Inverse kinematics** (IK) asks: the hand must be *there*, so what are the angles? This is the one you need for feet on stairs, a hand on a doorknob, or a robot arm. It's harder because there may be no solution (out of reach), exactly two (elbow up or down), or infinitely many (any chain with joints to spare).

#### Two Bones: Use the Law of Cosines

For a shoulder and elbow with lengths $L_1, L_2$ and a target at distance $D$, the elbow's bend $\theta$ (0 when straight) comes straight from a triangle:

$$
\cos\theta = \frac{D^2 - L_1^2 - L_2^2}{2L_1L_2}.
$$

No solution if $D > L_1 + L_2$ or $D < |L_1 - L_2|$. The *plane* of the bend is a free choice, set by a "pole vector" that says where the elbow or knee should point. Most human limbs in most games use exactly this.

#### Longer Chains: Iterate

**CCD** (cyclic coordinate descent): starting at the joint nearest the tip, rotate each joint so the tip points at the target. Sweep down to the root, then repeat. It's short, works with joint limits, and tends to curl the end of the chain most.

**FABRIK** (Forward And Backward Reaching Inverse Kinematics; Aristidou and Lasenby, 2011) forgets angles and moves *points*:

1. **Backward:** put the tip on the target. Slide the next joint along its line until the bone length is right. Continue to the root, which has now been dragged off its anchor.
2. **Forward:** put the root back. Repair the lengths outward to the tip.
3. Repeat until the tip is close enough.

![Four panels of a three-bone chain. Start: the chain points away from the target. Backward pass: the tip is on the target but the root has slid off its anchor. Forward pass: the root is pinned again and the tip is slightly off. After three rounds the tip is within one millimeter of the target.](figures/fabrik.svg)

*Figure 13. FABRIK on a three-bone chain, computed by `pe3d.fabrik`. The starting pose is shown in light gray.*

```python
chain = np.array([[0, 0, 0], [0, 1, 0], [0.1, 2, 0], [0.2, 2.8, 0.1]], dtype=float)
goal = m.vec(1.2, 0.8, 0.9)
for name, solver in (("FABRIK", m.fabrik), ("CCD", m.ccd)):
    joints, rounds = solver(chain, goal, tol=1e-4)
    print(f"{name:7} {rounds:>3} rounds, tip off by {m.length(joints[-1] - goal):.6f}")
```

```text
FABRIK    2 rounds, tip off by 0.000053
CCD       4 rounds, tip off by 0.000000
```

FABRIK usually needs few rounds and gives relaxed-looking poses. It does slow down when the target is right at the edge of reach.

Real robots add joint limits, collisions and singular poses, and usually lean on the **Jacobian**, the matrix of "how does the hand move if I nudge each joint?" The Linear Algebra guide's Section 36 introduces it.

#### From Points Back to Rotations

FABRIK gives joint *positions*, but a skeleton wants *rotations*. For each bone, use `quat_between(old_direction, new_direction)`, the shortest rotation from one direction to another:

$$
q = \operatorname{normalize}\big(1 + \mathbf{u}\cdot\mathbf{v},\ \mathbf{u}\times\mathbf{v}\big).
$$

It avoids trigonometry altogether, with one special case: exactly opposite directions, where any perpendicular axis will do. It also leaves twist about the bone unspecified, so for characters you add a rule for that.

> **Try It Yourself (6 mins):** (a) $L_1 = 1$, $L_2 = 0.9$, target at distance 1.3. What's the elbow's bend? (b) What are the nearest and farthest reachable distances for that arm? (c) Do one backward pass of FABRIK by hand for a 2D chain with joints at $x = 0, 1, 2$ on a line and target $x = 1.5$. Where does the root end up?

## Part 5: Project Gofer, a Robot Arm That Goes for Whatever You Click

### 30. The Plan, and Meshes You Can Trust

#### The Mission

Time to use nearly everything at once. **Project Gofer** is a tabletop robot arm with three objects in front of it: a blue striped block, an orange block and a gray can. You click one. The program works out which one you clicked, computes joint angles that reach it, swings the arm over with slerped rotations, grips it, carries it to a drop spot, and goes back to rest. Every pixel is drawn by our own renderer, on our own math library, with NumPy and nothing else. No OpenGL, no engine.

```mermaid
flowchart TD
    C["Click at a pixel"] --> R["Ray through that pixel (34)"]
    R --> P["Nearest triangle hit: which object?"]
    P --> I["IK: joint rotations that reach it (35)"]
    I --> A["Slerp from pose to pose (35)"]
    A --> H["Hierarchy: world matrices (31)"]
    H --> D["Rasterizer: clip, divide, z-buffer (32)"]
    D --> S["Shade with correct normals and UVs (33)"]
    S --> F["A finished frame"]
```

*Figure 14. Project Gofer's data flow, with the section that builds each piece.*

Every Python block in this part assumes one more line, `import gofer`. Run the project now to see where we're headed:

```bash
uv run --no-project --with numpy python code/gofer.py                # one still image
uv run --no-project --with numpy python code/gofer.py --frames 56    # the whole animation, as PNGs
```

The images land in a folder called `gofer_out`. To turn frames into a video, use `ffmpeg` if you have it: `ffmpeg -framerate 20 -i gofer_out/frame_%03d.png -pix_fmt yuv420p gofer.mp4`.

#### Meshes: Boxes and Cylinders

Every part is a box or a cylinder, stored as plain arrays: three corners per triangle, a normal per corner, and a UV per corner. Real formats share corners between triangles through an index list; we skip that for clarity.

Two choices are worth pointing out:

- **Boxes need 24 corners, not 8.** Each geometric corner belongs to three faces with three different normals. Share one averaged normal and the box shades like a melted soap bar.
- **Cylinders do the opposite.** Side normals point straight out from the axis and *are* shared between neighbors, so 24 flat strips shade like a smooth curve. Caps get their own flat normals.

#### Trust, but Verify the Winding

One backward triangle leaves a hole in your model. Checking them by eye is hopeless; checking with math is one line. The **signed volume** of a closed mesh is the sum, over its triangles, of $\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c})/6$. Each term is the volume of a sliver from the origin to that triangle, positive if the triangle faces away from the origin's side and negative otherwise. If all faces wind outward, the sum is the true volume. If the mesh is inside out, you get the same number with a minus sign.

```python
print("box 1 x 2 x 3     :", round(gofer.box((0, 0, 0), (1, 2, 3)).volume(), 6))
print("cylinder, 24 sides:", round(gofer.cylinder(1, 0, 1, 24).volume(), 4), " (pi =", round(np.pi, 4), ")")
flipped = gofer.box((0, 0, 0), (1, 2, 3))
flipped.tris = flipped.tris[:, [0, 2, 1]]                  # swap two corners of every triangle
print("inside-out box    :", round(flipped.volume(), 6))
```

```text
box 1 x 2 x 3     : 6.0
cylinder, 24 sides: 3.1058  (pi = 3.1416 )
inside-out box    : -6.0
```

The cylinder comes out a little under $\pi$ because a 24-sided prism fits inside the circle. (3D-print slicers and modeling tools use this same signed-volume trick to tell you your mesh is inverted.)

> **Try It Yourself (6 mins):** (a) How many triangles does our 24-sided cylinder have? (b) If you flip only *one* of the box's twelve triangles, does the volume become negative? Would the check still catch it? (c) Add a `cone` function modeled on `cylinder`, and test that its volume approaches $\tfrac13\pi r^2h$.

### 31. The Arm as a Hierarchy

#### Joints Are Nodes, Metal Hangs Off Them

The scene graph is Figure 4's. Each `Node` stores a translation, a quaternion and a uniform scale relative to its parent, and computes its world matrix by walking up:

```python
class Node:
    def __init__(self, t=(0, 0, 0), q=m.QUAT_IDENTITY, parent=None):
        self.t, self.q, self.parent = np.array(t, dtype=float), np.array(q), parent

    def world_from_local(self):
        parent_from_local = m.trs(self.t, self.q)
        if self.parent is None:
            return parent_from_local
        return self.parent.world_from_local() @ parent_from_local
```

(The project's version also carries a mesh and a color. A real engine would cache world matrices rather than recompute the chain for every node.)

The arm is four rotating joints:

| Joint | Offset from its parent | Turns about | Moves |
| :--- | :--- | :--- | :--- |
| Turret | sits on the base | local Y | Swings the whole arm around |
| Shoulder | 0.5 m up | local X | Raises and lowers the upper arm |
| Elbow | 1.0 m up the upper arm | local X | Bends the forearm |
| Wrist | 0.9 m up the forearm | local X (and Y) | Aims the hand |

The design rule that keeps this simple: **every link extends along its own +Y, and every joint sits at its own origin.** Pivots need no sandwich because each one is already at zero (Section 8's tip, applied). And following Section 9's warning, joints carry no scale. The meshes hang off as leaves.

#### Check It with Easy Angles

Before anything clever, pose the arm so you can predict the answer in your head. All joints at zero: the arm points straight up and the fingertips should be at $0.5 + 1.0 + 0.9 + 0.4 = 2.8$ m. Then bend the shoulder 90°. Positive rotation about X carries Y toward Z, so everything past the shoulder should stick out along +Z, at height 0.5 and reaching 2.3 m:

```python
scene = gofer.Scene()
print("straight up:", scene.fingertip())
scene.shoulder.q = m.quat((1, 0, 0), rad(90))
print("shoulder 90:", scene.fingertip())
scene.turret.q = m.quat((0, 1, 0), rad(90))
print("+ turret 90:", scene.fingertip())
```

```text
straight up: [0.  2.8 0. ]
shoulder 90: [0.  0.5 2.3]
+ turret 90: [2.3 0.5 0. ]
```

The turret carried +Z to +X, as $R_y$ should. Three prints, and we *know* the hierarchy, the quaternion order and the axis conventions are right. Skip this step and you'll be debugging all three through the lens of a broken IK solver.

> **Try It Yourself (6 mins):** (a) Predict the fingertip position with only the *elbow* bent 90°, then check. (b) What if both shoulder and elbow are bent 90°? (c) Print `scene.wrist.world_from_local()` for the last pose and read its columns: which way do the hand's axes point?

### 32. The Rasterizer

#### From Triangle to Pixels

This is the part GPUs do in hardware, in about sixty lines. For each triangle in clip space:

1. **Clip** against the near plane.
2. **Divide** by $w$ and map to pixels.
3. **Cull** it if it faces away.
4. For each pixel in its bounding box, compute **barycentric weights**.
5. Inside? Compare depth with the **z-buffer**.
6. Closest so far? **Interpolate** correctly, shade, and store.

#### Clipping: One Plane Is Enough

Triangles sticking out the sides are harmless, since we only loop over pixels that exist. Triangles crossing the near plane are not: past it lies $w = 0$ and a division by zero. So we cut the triangle where it crosses $z_\text{clip} = 0$. Walk around the edges, keep corners that are in front, and add a new corner wherever an edge crosses:

$$
t = \frac{z_0}{z_0 - z_1},\qquad \text{new corner} = \mathbf{p}_0 + t(\mathbf{p}_1 - \mathbf{p}_0).
$$

Attributes get the same $t$, with no perspective correction needed, because clip space hasn't been divided yet. A clipped triangle can come out as a quad, which we fan into two triangles. (This is the Sutherland–Hodgman algorithm, for one plane.)

#### Edge Functions

On screen, the signed area of the triangle formed by an edge and a pixel tells you which side of the edge the pixel is on. Divide all three such areas by the whole triangle's area and you have the barycentric weights from Section 24:

```python
def edge(ax, ay, bx, by, px, py):
    """Twice the signed area of (a, b, p)."""
    return (bx - ax) * (py - ay) - (px - ax) * (by - ay)

x, y = [2, 12, 2], [2, 2, 12]                        # a triangle, in pixels
area = edge(x[0], y[0], x[1], y[1], x[2], y[2])
px, py = 4.5, 6.5                                    # a pixel CENTER, hence the .5
w = [edge(x[1], y[1], x[2], y[2], px, py) / area,
     edge(x[2], y[2], x[0], y[0], px, py) / area,
     edge(x[0], y[0], x[1], y[1], px, py) / area]
print("weights", w, " inside:", min(w) >= 0, " sum:", sum(w))
```

```text
weights [0.3, 0.25, 0.45]  inside: True  sum: 1.0
```

Pixels are sampled at their **centers**, hence the half. Leave it out and your image is shifted half a pixel, and picking will disagree with drawing along every edge.

**Culling comes free.** A counterclockwise triangle has a positive area in NDC. Pixels flip Y, so on *our* screen a front face has **negative** area. Positive means we're looking at its back, so skip it. The sign flip there is exactly the kind of thing to write a comment about.

#### The Z-Buffer

One number per pixel, starting at 1 (far). A fragment is drawn only if its depth is smaller than what's stored. No sorting of triangles, no special cases for interlocking shapes. Because NDC depth is linear on screen (Section 13), it's interpolated with the plain weights; every other attribute uses the $1/w$-corrected ones.

The heart of `raster.py`, vectorized over the triangle's bounding box:

```text
z    = weights . ndc_z                         depth: plain weights
keep = inside and z < depth_buffer
ws   = weights * (1/w) ; ws = ws / sum(ws)     perspective-correct weights
color_buffer[keep] = shade(ws . attributes)
depth_buffer[keep] = z
```

A third buffer records **which object** owns each pixel. It costs one line, and Section 34 uses it to check our picking.

![Left: the rendered scene, with a robot arm on a checkered table and three objects; a cross marks a click on the orange block, 4.43 meters away. Right: the depth buffer of the same view converted to meters, shading smoothly from light (near) to dark (far).](figures/buffers.svg)

*Figure 15. Two buffers from the same render. The depth panel was converted from stored depth back to meters with $d = \frac{nf}{f - z(f-n)}$.*

> **Try It Yourself (7 mins):** (a) An edge goes from clip $z = 0.3$ to $z = -0.1$. At what $t$ is it cut? (b) Is the pixel center $(8.5, 8.5)$ inside the triangle in the code above? (c) What would you see if you forgot to clear the z-buffer between frames of an animation?

### 33. Shading, Normals and the Camera

#### The Render Loop

For each node: get its world matrix, cull its bounding box against the frustum, transform positions to clip space and normals to world space, and hand the triangles to the rasterizer.

```text
W        = node.world_from_local()
clip     = points @ (clip_from_world @ W).T          points are rows, so transposed
normals  = normals @ normal_matrix(W).T              inverse transpose, Section 5
```

(The project does the world step separately, because culling wants world-space bounds.) Our joints are rigid, so the inverse transpose equals the plain matrix here. We use it anyway: the day someone stretches a block, the lighting stays right.

#### The Simplest Light That Looks Good

A distant light with direction $\mathbf{l}$ (unit, pointing *toward* the light) brightens a surface by $\max(0, \mathbf{n}\cdot\mathbf{l})$. That's **Lambert's cosine law**: tilt a page away from a lamp and the same light spreads over more paper. Add a constant "ambient" term so shadows aren't black:

$$
\text{color} = \text{albedo}\cdot\big(0.28 + 0.85\max(0, \mathbf{n}\cdot\mathbf{l})\big).
$$

Two easily missed details:

- **Renormalize the normal per pixel.** Blending two unit vectors gives something shorter, which would leave a dark band across every curved surface.
- **Light in linear, store in sRGB.** Lighting math adds up physical light. Image files store values on a curve that suits our eyes. So we compute in linear values and convert at the very end (`to_srgb8`). Skip it and everything looks too dark and harsh.

The table's checkerboard is computed from UVs in the shader. It isn't decoration: a checkerboard is the best test pattern there is for perspective correction. If the interpolation were wrong, the squares would bend.

#### Smoothing the Edges

One sample per pixel makes staircase edges. We render at double width and height, and average each $2\times2$ group: **supersampling**. It's the brute-force cousin of the multisampling GPUs do.

```python
import time
scene, camera = gofer.Scene(), gofer.Camera()
scene.set_pose(gofer.REST)
fb, triangles = gofer.render(scene, camera, 640, 400, samples=2)
covered = (fb.ids >= 0).mean()
print(triangles, "triangles submitted;", f"{covered:.0%} of samples covered")
print("nearest depth stored:", round(fb.depth.min(), 4), " farthest:", round(fb.depth[fb.ids >= 0].max(), 4))
```

```text
672 triangles submitted; 40% of samples covered
nearest depth stored: 0.9766  farthest: 0.99
```

All that visible depth, from the front of the table to the back, is squeezed between 0.977 and 0.990. Section 14 wasn't exaggerating.

> **Try It Yourself (6 mins):** (a) A surface tilts 60° away from the light. By our formula, how bright is it relative to its albedo? (b) Change `LIGHT` in `gofer.py` to come from below. What looks wrong, and what does that tell you about how eyes read shape? (c) Change the camera's `fovy` to 80° and move the eye closer so the arm stays the same size. What changes?

### 34. Picking: Which Thing Did I Click?

#### Running the Camera Backward

Rendering takes a 3D point to a pixel. Picking goes the other way. A pixel has lost its depth, so it isn't a point any more but a whole **ray** of points that all land there.

Undo the steps in reverse. For pixel $(p_x, p_y)$ in a $W\times H$ window:

$$
x_\text{ndc} = \frac{2p_x}{W} - 1,\qquad y_\text{ndc} = 1 - \frac{2p_y}{H},\qquad
\mathbf{d}_\text{camera} = \left(\frac{a\,x_\text{ndc}}{g},\ \frac{y_\text{ndc}}{g},\ -1\right).
$$

Normalize, rotate into the world with the camera's pose (as a *direction*, so $w = 0$), and start from the camera's position. The general-purpose alternative is to push two NDC points, at depth 0 and 1, through the inverse of the whole clip-from-world matrix, divide each by its $w$, and connect them. That works for any projection, including orthographic.

```python
W, H = 640, 400
camera = gofer.Camera()
o, d = m.pixel_ray(412, 325, W, H, camera.fovy, camera.world_from_camera)
print("ray from", o, "direction", d)

# The general route: unproject two points through the inverse matrix.
inv = np.linalg.inv(camera.clip_from_world(W / H))
ndc = [2 * 412 / W - 1, 1 - 2 * 325 / H]
near, far = (inv @ [*ndc, z, 1] for z in (0, 1))
near, far = near[:3] / near[3], far[:3] / far[3]
print("same direction:", np.allclose(m.normalize(far - near), d))
```

```text
ray from [2.6 2.7 4.6] direction [-0.2994 -0.5457 -0.7826]
same direction: True
```

#### Finding the Nearest Hit

Test the ray against each object's bounding box, and on a hit, against its triangles with Möller–Trumbore. Keep the smallest $t$:

```python
scene = gofer.Scene()
scene.set_pose(gofer.REST)
node, distance, point = gofer.pick(scene, camera, 412, 325, W, H)
print(f"{node.name}, {distance:.3f} m away, at {np.round(point, 3)}")
node, *_ = gofer.pick(scene, camera, 5, 5, W, H)
print("clicking the sky:", node)
```

```text
orange block, 4.434 m away, at [1.272 0.28  1.129]
clicking the sky: None
```

#### Two Witnesses

Here's the best test in the project. The rasterizer knows which object owns each pixel (the ID buffer). The picker knows which object each ray hits. They share almost no code: one projects triangles onto the screen, the other shoots lines into the world. So pick 600 random pixels and demand that they agree:

```python
W, H = 320, 200
fb, _ = gofer.render(scene, camera, W, H, samples=1)
rng = np.random.default_rng(0)
agree = 0
for _ in range(600):
    x, y = rng.integers(0, W), rng.integers(0, H)
    node, *_ = gofer.pick(scene, camera, x + 0.5, y + 0.5, W, H)
    owner = scene.nodes[fb.ids[y, x]] if fb.ids[y, x] >= 0 else None
    agree += node is owner
print(agree, "of 600 agree")
```

```text
600 of 600 agree
```

That single number exercises the view matrix, the projection, the viewport flip, culling, winding, the z-buffer and the ray math. When two independent routes agree, you can stop wondering. (The ID buffer is also a legitimate picking method in its own right. Many editors use it, because it's exact for anything you can draw.)

> **Try It Yourself (6 mins):** (a) What are the ray's camera-space components for the exact center of the window? (b) Remove the `+ 0.5` from the test. Does it still get 600? Where do you expect the disagreements? (c) How would you make the picker ignore the arm and the table, so that a click "through" the arm still selects a block?

### 35. Reaching and Moving

#### From Target to Joint Rotations

The hand should come down vertically over the block. That one design decision makes the problem easy:

1. **Wrist target.** The hand is 0.4 m long and points straight down, so the wrist must be 0.4 m above the grip point.
2. **Turret.** The arm bends in one vertical plane, so turn that plane to contain the wrist. With our axes the yaw is `atan2(x, z)`: the arm at rest swings in the +Z direction, and positive yaw carries Z toward X.
3. **Shoulder and elbow.** In the turret's frame it's now a flat two-bone problem. Run FABRIK from an "elbow up" starting guess.
4. **Joint angles.** Read each bone's direction and convert it to an angle about X. The elbow's angle is *relative* to the upper arm, so subtract.
5. **Wrist.** Whatever's left over to make the hand point down: $180°$ minus the forearm's angle. Plus a twist about its own axis to line the fingers up with the block's faces.

```python
scene = gofer.Scene()
tip = m.vec(1.2, 0.15, 0.95)                            # the orange block's center
turret, shoulder, elbow, wrist = gofer.solve_reach(tip, block_yaw=-0.3)
scene.set_pose([turret, shoulder, elbow, wrist])
print("asked for", tip, " got", scene.fingertip())
for name, q in (("turret", turret), ("shoulder", shoulder), ("elbow", elbow)):
    axis, angle = m.quat_to_axis_angle(q)
    print(f"{name:9} {np.degrees(angle):6.2f} degrees about {np.round(axis, 3)}")
```

```text
asked for [1.2  0.15 0.95]  got [1.2  0.15 0.95]
turret     51.63 degrees about [0. 1. 0.]
shoulder   53.99 degrees about [1. 0. 0.]
elbow      72.71 degrees about [1. 0. 0.]
```

**Check the elbow against Section 29's formula.** The wrist target is $(1.2, 0.55, 0.95)$, and the shoulder is at height 0.5, so $D^2 = 1.2^2 + 0.05^2 + 0.95^2 = 2.345$. Then $\cos\theta = (2.345 - 1 - 0.81)/1.8 = 0.2972$, so $\theta = 72.71°$. The iterative solver and the closed form agree.

#### Moving: Slerp Each Joint

The motion is a list of key poses: hover, grip, lift, hover over the drop, place, lift, rest. Between keys, slerp each joint's quaternion separately with a smoothstep-eased $t$. Blending *joints* rather than world positions means every in-between frame is a legal pose with rigid bones. The hand travels in an arc rather than a straight line, which looks natural for an arm. If you needed a straight line, for a robot drawing or welding, you'd solve IK at many points along that line instead.

![Six rendered frames of the robot arm: hovering over the orange block, gripping it, lifting it, swinging it across the table, placing it near the striped block, and returning to rest.](figures/gofer_frames.svg)

*Figure 16. Six frames from the finished animation. Every pixel came from `raster.py`.*

#### Gripping Is Re-Parenting

At the end of the "grip" move, the block becomes a child of the wrist, with its local transform set so that it doesn't jump (Section 9). At "place" it's handed back to the world:

```python
scene = gofer.Scene()
scene.set_pose(gofer.REST)
block = scene.blocks[1]
start = block.world_from_local()[:3, 3].copy()
frames = sum(1 for _ in gofer.pick_and_place(scene, block, gofer.DROP, frames_per_move=8))
print(frames, "frames; block went from", start, "to", block.world_from_local()[:3, 3])
```

```text
56 frames; block went from [1.2  0.15 0.95] to [-0.75  0.15  1.35]
```

> [!CAUTION]
> **This arm has no idea what's in its way.** It happily swings through other objects. Real robots need collision checking, joint and speed limits, and an emergency stop. If you connect this math to actual motors, start at very low speed with your hand on the power switch, and follow the manufacturer's safety instructions.

> **Try It Yourself (7 mins):** (a) What's the farthest from the base axis that Gofer can grip something resting on the table with its center at height 0.15? (Hint: the wrist sits at height 0.55, the shoulder at 0.5.) (b) What does `solve_reach` do for a target beyond that? Try $(3, 0.15, 0)$. (c) Replace `slerp` in `blend_pose` with `m.nlerp`. Can you see a difference?

### 36. Testing 3D Code, and What We Built

#### 3D Code Fails Quietly

A wrong sign in a web form throws an error. A wrong sign in a rotation renders a *slightly* odd picture. So 3D code needs tests more than most code does, and luckily it's unusually easy to test, because the math is full of facts that must hold. The kinds that earn their keep, all in `test_pe3d.py`:

| Kind of test | Example |
| :--- | :--- |
| **Landmarks** | $R_z(90°)$ sends X to Y. The eye maps to the origin. Near maps to depth 0. |
| **Round trips** | Quaternion to matrix and back. Decompose, then rebuild. |
| **Invariants** | Rotations keep lengths. IK keeps bone lengths. Normals stay perpendicular. |
| **A second opinion** | Our rotations against SciPy's, on hundreds of random inputs |
| **Two routes** | Picking against the ID buffer. FABRIK against the law of cosines. |
| **Nasty inputs** | Exactly 180° turns, looking straight down, triangles behind the camera |

Random inputs beat hand-picked ones, because hand-picked ones tend to be zeros and ones, where sign errors hide. But fix the random seed, so failures repeat.

```bash
uv run --no-project --with numpy --with scipy python code/test_pe3d.py
```

```text
.........................
----------------------------------------------------------------------
Ran 25 tests in 0.442s

OK
```

> [!TIP]
> **Never compare floats with `==`.** Use `np.allclose`, and compare quaternions with $|q_1\cdot q_2| \approx 1$ so the double cover doesn't fail you at random.

#### What You Built, and How It Differs from the Real Thing

About 400 lines of renderer and robot on top of about 550 lines of math. A $640\times400$ frame, with four samples per pixel and 672 triangles, took under a tenth of a second on the Apple silicon Mac used to write this guide. A GPU draws millions of triangles in less time. The gap isn't better math. It's thousands of these same edge-function tests running at once, in silicon (see *Modern GPU Design*).

What's missing, if you want to keep going: shadows (render depth from the light's point of view, then compare), textures with filtering, specular highlights, clipping against all six planes, transparency, and indexed meshes loaded from a glTF file. Each is a weekend, and you have the math for all of them.

> **Try It Yourself (10 mins):** Break it on purpose. Make each of these small changes to `pe3d.py`, run the tests, and note which fail: (a) flip one sign in `rot_y`; (b) swap the two arguments of the `true_up` cross product in `look_at_pose`; (c) remove the `if a @ b < 0` in `nlerp`. Undo each one. Did the tests catch all three? If one slipped through, write the test that would have caught it.

## Part 6: When It Goes Wrong, and Where to Go Next

### 37. Floating-Point Trouble and Large Worlds

#### Floats Are a Ruler with Uneven Marks

A 32-bit float carries about seven significant decimal digits, wherever the decimal point is. Near 1, neighboring values are about 0.0000001 apart. Near a million, they're 0.06 apart. In meters:

```python
for x in (1, 1_000, 10_000, 100_000, 1_000_000, 10_000_000):
    print(f"{x:>10,} m from the origin: positions snap to {float(np.spacing(np.float32(x))) * 1000:10.4f} mm")
```

```text
         1 m from the origin: positions snap to     0.0001 mm
     1,000 m from the origin: positions snap to     0.0610 mm
    10,000 m from the origin: positions snap to     0.9766 mm
   100,000 m from the origin: positions snap to     7.8125 mm
 1,000,000 m from the origin: positions snap to    62.5000 mm
10,000,000 m from the origin: positions snap to  1000.0000 mm
```

At 10 km from the origin, a vertex can only sit on a grid of about 1 mm. That sounds fine, until you do arithmetic: every matrix product and subtraction adds its own rounding, and animation needs sub-millimeter steps to look smooth. The symptoms are famous: models that shimmer, a first-person weapon that trembles, physics that jitters, and all of it gets worse the farther you walk from the origin.

#### The Real Culprit: Big Minus Big

The view matrix subtracts the camera's position from everything. If both are at 1,000,000 m and the object is 2 m away, you subtract two huge numbers to get a small one, and the rounding of the huge ones is all that's left. It's called **catastrophic cancellation**. The cure is to do *that one subtraction* in 64-bit and hand the GPU small numbers:

```python
eye = np.array([1_000_000.0, 50.0, 2_000_000.0])
point = eye + [0.3, -0.2, -2.0]                                # true offset from the camera

f = np.float32
naive = (point.astype(f) - eye.astype(f)).astype(float)       # round first, then subtract
relative = (point - eye).astype(f).astype(float)              # subtract in 64-bit, then round
print("true offset    ", point - eye)
print("32-bit all through", naive)
print("camera-relative", relative)
```

```text
true offset     [ 0.3 -0.2 -2. ]
32-bit all through [ 0.3125 -0.2    -2.    ]
camera-relative [ 0.3 -0.2 -2. ]
```

The naive version put the point 1.25 cm off in X, because the nearest grid mark was 0.3125. (Z got lucky: 2.0 lands exactly on the grid.) Move the camera a hair and the error jumps to a different value. That jumping is the jitter. The four standard cures:

1. **Camera-relative rendering.** Compute `camera_from_local` on the CPU in 64-bit, then convert. Never send a huge world matrix to a shader.
2. **Floating origin.** When the player strays too far, shift the whole world so they're back near zero.
3. **Tiles or sectors.** Store position as "which cell" plus a small offset within it.
4. **64-bit positions.** Unreal Engine 5 (Large World Coordinates) stores world positions as doubles on the CPU, with a default world limit of 88 million km, versus about 21 km in Unreal Engine 4. GPUs still mostly want 32-bit, so the rendering side uses tricks 1 and 3.

#### Smaller Traps

- **`acos` near 1.** The angle between two nearly parallel vectors via $\arccos(\mathbf{a}\cdot\mathbf{b})$ loses about half its digits, and a dot product of 1.0000001 gives `nan`. Clamp it, or better, use $\operatorname{atan2}(\|\mathbf{a}\times\mathbf{b}\|,\ \mathbf{a}\cdot\mathbf{b})$, which is accurate everywhere.
- **Fixed epsilons.** `abs(a - b) < 0.00001` is too strict for kilometers and too loose for microns. Scale the tolerance to the size of the numbers.
- **Accumulated time.** A clock stored as 32-bit seconds has a resolution of about 8 ms after a day of running. Animations stutter on servers that never restart. Keep time in 64-bit or integers.
- **Self-intersection.** A shadow ray starting exactly on a surface can hit that same surface. Nudge the origin along the normal by a small amount that grows with the size of the coordinates.

```python
tiny = 1e-4                                                    # radians
a, b = np.array([1, 0, 0], f), np.array([np.cos(tiny), np.sin(tiny), 0], f)
print("true angle:", tiny)
print("acos      :", float(np.arccos(np.clip(a @ b, -1, 1))))
print("atan2     :", round(float(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)), 10))
```

```text
true angle: 0.0001
acos      : 0.0
atan2     : 0.0001
```

> **Try It Yourself (6 mins):** (a) Roughly how far from the origin does 32-bit spacing first reach 1 cm? (b) A satellite viewer uses Earth-centered coordinates in meters (Earth's radius is about 6,371,000). What's the 32-bit grid at the surface? (c) `np.float32(16777216) + np.float32(1)`: predict, then check.

### 38. Beyond: Dual Quaternions and Geometric Algebra

You can stop here and be thoroughly Pro Enough. This section exists so two scary names won't be scary when you meet them.

#### Dual Quaternions: Rotation and Translation in One Object

A quaternion holds a rotation. A **dual quaternion** holds a whole rigid motion, in eight numbers:

$$
\hat q = r + \varepsilon\,d,\qquad d = \tfrac12\,(0, \mathbf{t})\,r,
$$

where $r$ is the rotation quaternion, $\mathbf{t}$ the translation, and $\varepsilon$ a strange unit with $\varepsilon^2 = 0$. Multiply two of them, dropping every $\varepsilon^2$ term, and you get the combined motion, exactly like multiplying two rigid $4\times4$ matrices.

```python
def dq_mul(a, b):
    """(ra + e da)(rb + e db), dropping e squared."""
    return m.quat_mul(a[0], b[0]), m.quat_mul(a[0], b[1]) + m.quat_mul(a[1], b[0])

def dq_point(dq, p):
    r, d = dq
    return m.quat_rotate(r, p) + 2 * m.quat_mul(d, m.quat_conj(r))[1:]

A = m.dual_quat(m.rot_y(rad(90)), m.vec(1, 0, 0))
B = m.dual_quat(m.rot_x(rad(30)), m.vec(0, 2, 0))
MA = m.translation([1, 0, 0]) @ m.linear(m.rot_y(rad(90)))
MB = m.translation([0, 2, 0]) @ m.linear(m.rot_x(rad(30)))
p = m.vec(0.3, 0.4, 0.5)
print("dual quaternions:", dq_point(dq_mul(A, B), p))
print("matrices        :", m.transform_point(MA @ MB, p))
```

```text
dual quaternions: [ 1.633   2.0964 -0.3   ]
matrices        : [ 1.633   2.0964 -0.3   ]
```

Their selling point is **blending**. Average two rigid matrices and you get mush (Figure 11's pinch). Average two dual quaternions, renormalize, and you get another clean rigid motion: a **screw**, a turn combined with a slide along the turning axis, like a bolt going in. That's why they fix skinning, and why roboticists like them for describing joints. The double-cover sign check applies here too.

#### Geometric Algebra: One Language for All of It

You may have wondered why 3D needs so many different objects: vectors, normals that transform oddly, planes, quaternions with half-angles, dual quaternions, the cross product that only works in 3D. **Geometric algebra** (GA) says they're all pieces of one system. The central idea is to multiply vectors with a product that keeps *both* the dot part and an area part:

$$
\mathbf{a}\mathbf{b} = \mathbf{a}\cdot\mathbf{b} + \mathbf{a}\wedge\mathbf{b}.
$$

The second piece is a **bivector**, an oriented patch of plane, and it's what the cross product was impersonating. Some mysteries then dissolve:

- Rotations happen *in a plane*, not "about an axis." Quaternions' $i, j, k$ are really the three coordinate planes. In GA they're called **rotors**.
- The half-angle is natural: two mirror reflections make a rotation by *twice* the angle between the mirrors. The sandwich $q\mathbf{v}q^*$ is those two reflections.
- **Projective geometric algebra** (PGA) adds one more dimension and gets planes, lines, points and rigid motions (dual quaternions, again) from the same product, with one formula for "where do these two things meet?"

Should you rewrite your engine in it? Probably not. Hardware, file formats and your teammates speak matrices and quaternions. But it's a lovely explanation of *why* the tools in this guide look the way they do. Appendix C has starting points.

> **Try It Yourself (6 mins):** (a) Write the dual quaternion for a pure translation by $(2, 4, 6)$. (b) What do you get when you square it with `dq_mul`, and does it make sense? (c) Reflect $(1, 0)$ across the X axis, then across a line at 30°. By what angle did it turn in total?

### 39. My Object Is Inside Out, Mirrored, or on the Moon

#### First, Three Moves That Solve Most of It

**1. Shrink the scene.** One triangle or one axis-colored arrow, at the origin, identity transform, camera at $(0, 0, 5)$ looking at the origin. If that draws, add your real transforms back one at a time. Whichever one breaks it is your culprit.

**2. Draw the axes.** Attach three labeled lines (X, Y, Z) to every object you're confused about. Label them with letters; don't count on telling red from green. Most orientation bugs are obvious in two seconds with axes and invisible without them.

**3. Follow one vertex.** Print it in every space, as in Section 12, and stop at the first number that surprises you. Is the camera-space $z$ negative? Is $w$ positive? Is NDC inside the box?

Now find your symptom.

#### Symptom: Nothing on screen

| Check | Why |
| :--- | :--- |
| Is the camera inside or facing away from the object? | Camera-space $z$ should be negative |
| Is NDC depth outside 0 to 1? | Wrong depth convention, or near and far swapped |
| Reversed-Z with the clear value still 1, or the test still "less" | Every fragment fails the depth test |
| Culling the wrong side | Turn culling off for a moment; if it appears, it's winding |
| Is any number `nan`? | You normalized a zero vector somewhere upstream |
| Is the matrix transposed? | Look for the translation in the bottom row |

#### Symptom: Inside out (you see the far interior walls)

| Check | Why |
| :--- | :--- |
| Negative determinant somewhere up the hierarchy | A mirror flips winding. glTF requires renderers to flip the front face when it's negative; do likewise |
| Handedness conversion without reversing the triangles | Same reason |
| Front-face setting | OpenGL's default front is counterclockwise; Direct3D's and Metal's is clockwise |
| Depth test backward or depth buffer missing | Far surfaces draw over near ones, which looks *similar*. Turn culling on: if it persists, suspect depth |

#### Symptom: Mirrored (text reads backward)

| Check | Why |
| :--- | :--- |
| One axis flipped between tools | Left- and right-handed data mixed (Section 4) |
| Upside down as well? | Vulkan's Y-down, or a texture origin difference |
| A cross product with swapped arguments in look-at | Right became left |

#### Symptom: On the moon (wrong place or size)

| Check | Why |
| :--- | :--- |
| Off by 100 | Centimeters against meters |
| Off by 25.4 or 39.37 | Inches got involved |
| Orbits when it should spin | $RT$ instead of $TR$, or the wrong pivot |
| Moves twice as far as its parent | Parent transform applied twice |
| Jumps when attached | Re-parented without converting to local (Section 9) |
| Lying on its back | Z-up data in a Y-up world: a missing 90° turn about X |

#### Symptom: Rotating strangely

| Check | Why |
| :--- | :--- |
| Spins about 57 times too fast or slow | Degrees against radians ($180/\pi\approx57.3$) |
| Turns the opposite way | Handedness, or the inverse (transpose) rotation |
| Takes the long way round | Missing double-cover check (Section 19) |
| Fine until you look straight up | Gimbal lock, or look-at's parallel up hint |
| Upside down when it should be unrotated | Quaternion $w$ first against last (Section 18) |
| Slowly skews or swells | Not re-normalizing (Section 20) |

#### Symptom: Lighting and surfaces

| Check | Why |
| :--- | :--- |
| Shading slides as the object rotates | Normals not transformed, or lit in the wrong space |
| Wrong only on stretched objects | Needs the inverse transpose (Section 5) |
| Bumps look like dents | Normal-map green channel (Section 26) |
| Flickering stripes far away | Z-fighting: raise the near plane, use reversed-Z (Section 14) |
| Everything trembles, worse far from the origin | 32-bit precision (Section 37) |
| Textures swim or bend | Perspective correction (Section 13) |

#### The Rule Against Sign-Flipping

When something's backward, the temptation is to sprinkle minus signs until it looks right. Please don't. There are only a few signs in the pipeline, so random flipping *will* find a combination that looks right from this angle, by adding a second bug that hides the first. Then the next feature breaks both. Find which space the first wrong number appears in, fix the one line responsible, and write a test with an *asymmetric* object: a letter F, not a cube. A cube looks correct in 24 orientations. An F looks correct in one.

> **Try It Yourself (6 mins):** Diagnose each. (a) An imported character is 100 times too large and lying face down. (b) A mirrored copy of a car (scale X by −1) shows its interior. (c) A turret tracks well until the target flies directly overhead, then spins wildly. (d) A health bar shows up for an enemy behind you. (e) A picked-up lantern appears at the character's feet instead of in the hand.

### 40. Where to Go Next

#### You Can Now

Say which space a number is in. Build a TRS and read it back. Derive a projection matrix for any convention. Explain why $q$ and $-q$ are the same rotation. Cast a ray, cull a box, bend an elbow, and find a flipped sign on purpose rather than by luck. That's a real, transferable skill set: engines come and go, and none of this changes.

#### Good Next Projects

| If you liked… | Try | You'll add |
| :--- | :--- | :--- |
| The rasterizer | Loading a glTF model and drawing it with textures | File parsing, index buffers, mipmaps |
| Rays | A small path tracer | Materials, light transport, a BVH |
| The arm | The same IK on a hobby robot arm | Joint limits, calibration, safety |
| Quaternions | Phone orientation from its gyroscope and accelerometer | Sensor fusion, filtering |
| Curves | A roller coaster with banked track | Arc length, frames, physics |
| Speed | Port `raster.py` to a compute shader | Parallel thinking |

#### In the Series

*Linear Algebra* is the foundation (eigenvectors, SVD, least squares). *Modern GPU Design* explains the hardware that runs this pipeline. *3D Modeling* and *Organic Modeling & Digital Sculpting* make the meshes; *3D Printing & CAD* makes them solid. *Physics* gives spinning things their reasons, *Python* sharpens the tool you used here, and *C* or *Rust* is where you'd rewrite the inner loops.

> **Try It Yourself (as long as you like):** Take the phone from Section 1. Write the matrix for each of the two turns, multiply them in both orders, and check that the math agrees with your hands. Then add something new to Project Gofer: a second light, a taller block, stacking. You have every tool it needs.

## Appendix A: The "Pro Enough" 3D Math Cheat Sheet

### Our Conventions

| Choice | This guide | Watch out for |
| :--- | :--- | :--- |
| Handedness | Right-handed: +X right, +Y up, +Z toward you | Unity and Unreal are left-handed |
| Camera | Looks along −Z | Unity cameras look along +Z, Unreal's along +X |
| Vectors | Columns: $M\mathbf{v}$; $BA$ means A first | Unreal and DirectXMath use rows, A first in $AB$ |
| Rotation sign | Counterclockwise with the axis pointing at you | Clockwise in left-handed systems |
| Quaternion | $(w, x, y, z)$, Hamilton product | glTF, SciPy, Unity and three.js store $w$ last |
| Euler angles | $R_y(\text{yaw})R_x(\text{pitch})R_z(\text{roll})$ | Every tool differs |
| Depth | 0 near, 1 far | OpenGL default −1 to 1; reversed-Z is 1 to 0 |
| Front face | Counterclockwise | Direct3D and Metal default to clockwise |
| Units | Meters, radians | Unreal uses centimeters |

### Vectors

| I want to… | Formula | Note |
| :--- | :--- | :--- |
| Get a length | $\lVert\mathbf{v}\rVert = \sqrt{\mathbf{v}\cdot\mathbf{v}}$ | Compare squared lengths to skip the root |
| Get a direction | $\hat{\mathbf{v}} = \mathbf{v}/\lVert\mathbf{v}\rVert$ | Guard against zero |
| Test "same way?" | $\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ | Positive: under 90° |
| Get a perpendicular | $\mathbf{a}\times\mathbf{b}$ | Order sets the direction |
| Get an accurate angle | $\operatorname{atan2}(\lVert\mathbf{a}\times\mathbf{b}\rVert, \mathbf{a}\cdot\mathbf{b})$ | Better than arccos |
| Get a triangle's normal | $(B-A)\times(C-A)$ | Half its length is the area |
| Transform a point, a direction | $w = 1$, $\ w = 0$ | |
| Transform a normal | $(M^{-1})^\mathsf{T}\mathbf{n}$, normalize | Upper $3\times3$ only |

### Matrices

| I want to… | Formula | Note |
| :--- | :--- | :--- |
| Place an object | $M = T\,R\,S$ | Scale first, translate last |
| Turn about a pivot $\mathbf{p}$ | $T(\mathbf{p})\,R\,T(-\mathbf{p})$ | |
| Go up a hierarchy | $M_{W\leftarrow C} = M_{W\leftarrow P}M_{P\leftarrow C}$ | Neighboring names match |
| Undo a rigid transform | $R^\mathsf{T}$, $\ -R^\mathsf{T}\mathbf{t}$ | No general inverse needed |
| Get the view matrix | Inverse of the camera's world matrix | Rows are right, up, back |
| Re-parent without a jump | $M_{\text{new}\leftarrow C} = M_{W\leftarrow\text{new}}^{-1}M_{W\leftarrow C}$ | |
| Detect a mirror | $\det < 0$ | Winding flips |
| Convert between axis conventions | $C\,M\,C^{-1}$ | For matrices; points need only $C$ |

### Projection and Depth

With $g = 1/\tan(\text{fovy}/2)$, aspect $a$, near $n$, far $f$:

$$
P = \begin{pmatrix} g/a & 0 & 0 & 0\\ 0 & g & 0 & 0\\ 0 & 0 & A & B\\ 0 & 0 & -1 & 0\end{pmatrix}
$$

| Depth style | $A$ | $B$ |
| :--- | :--- | :--- |
| 0 near, 1 far (this guide) | $-\dfrac{f}{f-n}$ | $-\dfrac{nf}{f-n}$ |
| OpenGL, −1 to 1 | $-\dfrac{f+n}{f-n}$ | $-\dfrac{2nf}{f-n}$ |
| Reversed, 1 to 0 | $\dfrac{n}{f-n}$ | $\dfrac{nf}{f-n}$ |
| Reversed, infinite far | $0$ | $n$ |

| I want to… | Formula |
| :--- | :--- |
| Go from NDC to pixels | $p_x = \frac{x+1}{2}W,\quad p_y = \frac{1-y}{2}H$ |
| Get distance from depth (0 to 1) | $d = \dfrac{nf}{f - z(f-n)}$ |
| Get distance from reversed infinite depth | $d = n/z$ |
| Interpolate correctly in perspective | Lerp $u/w$ and $1/w$ on screen, then divide |
| Get the horizontal field of view | $2\arctan(a\tan(\text{fovy}/2))$ |

### Rotation

| From | To | How |
| :--- | :--- | :--- |
| Axis–angle | Matrix | $R = I + \sin\theta\,K + (1-\cos\theta)K^2$ |
| Matrix | Angle | $\theta = \arccos\frac{\text{trace}-1}{2}$ |
| Axis–angle | Quaternion | $(\cos\frac\theta2,\ \sin\frac\theta2\,\hat{\mathbf{u}})$ |
| Quaternion | Angle | $2\operatorname{atan2}(\lVert\mathbf{v}\rVert, w)$ |
| Two directions | Quaternion | normalize $(1+\mathbf{u}\cdot\mathbf{v},\ \mathbf{u}\times\mathbf{v})$ |

| Quaternion job | Formula |
| :--- | :--- |
| Rotate a vector | $q\,\mathbf{v}\,q^*$ |
| Combine: $a$ first, then $b$ | $b\,a$ |
| Invert (unit) | $q^* = (w, -x, -y, -z)$ |
| Difference, world side | $q_\text{to}\,q_\text{from}^*$ |
| Take the short way | If $q_1\cdot q_2 < 0$, negate one |
| Slerp | $\dfrac{\sin((1-t)\Omega)\,q_1 + \sin(t\Omega)\,q_2}{\sin\Omega}$ |
| Step by angular velocity (world) | $q \leftarrow \text{quat}(\hat{\boldsymbol\omega}, \lVert\boldsymbol\omega\rVert\,dt)\,q$ |

### Hits and Distances

| Shape | Test |
| :--- | :--- |
| Plane, signed distance | $\mathbf{n}\cdot\mathbf{p} + d$ |
| Ray and plane | $t = -(\mathbf{n}\cdot\mathbf{o}+d)/(\mathbf{n}\cdot\mathbf{d})$ |
| Ray and sphere | $t = -b \pm\sqrt{b^2 - (\mathbf{m}\cdot\mathbf{m}-r^2)}$, with $\mathbf{m}=\mathbf{o}-\mathbf{c}$, $b=\mathbf{m}\cdot\mathbf{d}$ |
| Ray and box | Latest entry, earliest exit, over three slabs |
| Ray and triangle | Möller–Trumbore: hit if $u, v \ge 0$, $u+v\le1$, $t\ge0$ |
| Sphere in frustum | Outside if signed distance $< -r$ for any plane |
| Box against plane | Reach $r = \lvert n_x\rvert h_x + \lvert n_y\rvert h_y + \lvert n_z\rvert h_z$ |

### Who Uses What

| | Hand, up | Forward | Stored quaternion | Units |
| :--- | :--- | :--- | :--- | :--- |
| **glTF 2.0** | Right, +Y | +Z for models, −Z for cameras | $x, y, z, w$ | m |
| **Blender** | Right, +Z | −Z for cameras | $w, x, y, z$ | m by default |
| **Godot 4** | Right, +Y | −Z | $x, y, z, w$ | m |
| **three.js** | Right, +Y | −Z for cameras | $x, y, z, w$ | your choice |
| **Unity** | Left, +Y | +Z | $x, y, z, w$ | m |
| **Unreal Engine 5** | Left, +Z | +X | $x, y, z, w$ | cm |

### Greek Letters in This Guide

| Letter | Name | Used for |
| :--- | :--- | :--- |
| $\alpha, \beta$ | alpha, beta | Two separate angles |
| $\theta$ | theta | A rotation angle, or the angle between vectors |
| $\lambda$ | lambda | Screen-space blend weights |
| $\Omega$ | capital omega | Angle between two quaternions, in slerp |
| $\boldsymbol\omega$ | omega | Angular velocity (rad/s) |
| $\Delta$ | capital delta | "Change in" |
| $\varepsilon$ | epsilon | The dual unit, with $\varepsilon^2 = 0$ |
| $\pi$ | pi | Half a turn, in radians |

### The Five-Second Sanity Checks

1. Rotation matrix: columns have length 1, determinant is +1.
2. Affine matrix: bottom row is $0, 0, 0, 1$.
3. View matrix: sends the eye to $(0,0,0)$.
4. Projection: near goes to depth 0 and far to 1 (or your convention's values).
5. Quaternion: length 1. "No rotation" has $w = \pm1$.
6. Bind pose: skinning changes nothing.
7. Mesh: signed volume is positive.

## Appendix B: The "Pro Enough" Glossary

### A

- **AABB (Axis-Aligned Bounding Box):** The smallest box around an object with sides parallel to the axes. Cheap to test.
- **Affine transform:** Any mix of linear map and translation. Keeps straight lines straight and parallels parallel. Bottom row $0, 0, 0, 1$.
- **Albedo:** A surface's base color, before any light.
- **Ambient light:** A constant brightness added so unlit sides aren't black.
- **Angular momentum:** The spin quantity that stays constant when nothing twists an object.
- **Angular velocity:** A vector along the spin axis whose length is the spin rate, in radians per second.
- **API (Application Programming Interface):** The set of calls a library offers, such as Vulkan or Metal.
- **Arc-length table:** A lookup from distance along a curve to its parameter $t$, for constant-speed motion.
- **Aspect ratio:** Width divided by height.
- **Axis–angle:** A rotation given as one axis and one angle.

### B

- **Barycentric coordinates:** Three weights, summing to 1, that locate a point in a triangle.
- **Basis:** The set of axis vectors a coordinate system is built on.
- **Bézier curve:** A curve made by repeated lerping between control points.
- **Bind pose:** The pose a character's mesh was in when it was attached to its skeleton.
- **Bitangent:** The surface direction in which texture coordinate $v$ increases.
- **Bivector:** In geometric algebra, an oriented patch of a plane. What rotations really happen "in."
- **Blender:** Free, open-source 3D software. Right-handed, Z-up.
- **B-spline:** A very smooth curve that glides near its control points without passing through them.
- **BVH (Bounding Volume Hierarchy):** A tree of boxes within boxes, for skipping most ray tests.

### C

- **CAD (Computer-Aided Design):** Software for precise, engineering-grade models.
- **Camera space:** Coordinates measured from the camera, which sits at the origin looking along −Z here. Also *view space* or *eye space*.
- **Capsule:** A line segment with a radius. A popular character collider.
- **Catastrophic cancellation:** Losing nearly all your precision by subtracting two large, nearly equal numbers.
- **Catmull–Rom spline:** A smooth curve that passes through all its points.
- **CCD (Cyclic Coordinate Descent):** An IK method that rotates one joint at a time toward the target.
- **Centripetal Catmull–Rom:** A variant that avoids loops when points are unevenly spaced.
- **Checkerboard:** The best test pattern for texture and perspective bugs.
- **Clip space:** Four-number coordinates right after the projection matrix, before dividing by $w$.
- **Clipping:** Cutting away the parts of a triangle outside the visible region.
- **Column vector:** A vector written vertically, multiplied as $M\mathbf{v}$.
- **Column-major, row-major:** Two orders for storing a matrix in memory: column by column, or row by row.
- **Compute shader:** A GPU program for general calculation rather than drawing.
- **Conjugate:** A quaternion with its vector part negated. For unit quaternions, the inverse rotation.
- **CPU (Central Processing Unit):** The computer's general-purpose processor.
- **Cramer's rule:** Solving a small linear system with determinants.
- **Cross product:** A vector perpendicular to two others, with length equal to the area they span.
- **Culling:** Skipping things that can't be seen: back faces, or objects outside the frustum.

### D

- **De Casteljau's algorithm:** Evaluating a Bézier curve by repeated lerps.
- **Decomposition:** Splitting a matrix back into translation, rotation, scale and perhaps shear.
- **Depth buffer:** See *Z-buffer*.
- **Depth test:** Comparing a new fragment's depth with the stored one to decide which is visible.
- **Determinant:** How much a matrix scales volume. Negative means it mirrors.
- **Direct3D:** Microsoft's graphics API.
- **DirectXMath:** Microsoft's C++ math library. Row vectors.
- **Dot product:** A number measuring how much two vectors agree. $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$.
- **Double cover:** The fact that $q$ and $-q$ are the same rotation.
- **Double reflection:** A method of carrying a frame along a curve using two mirror flips per step.
- **Drift:** The slow growth of rounding errors in repeatedly multiplied rotations.
- **Dual quaternion:** Eight numbers representing a rotation and translation together. Blends cleanly.

### E

- **Easing:** Changing an animation's speed so it starts and stops gently.
- **Edge function:** Twice the signed area of an edge and a pixel. Its sign tells which side the pixel is on.
- **Eigen:** A widely used C++ linear algebra library.
- **Epsilon:** A small tolerance for comparing floating-point numbers.
- **Euler angles:** A rotation described as three turns about axes, in a stated order.
- **Extrinsic rotations:** Successive turns about fixed world axes. Compare *intrinsic*.

### F

- **FABRIK (Forward And Backward Reaching Inverse Kinematics):** An IK method that moves joint positions instead of angles.
- **Far plane:** The distance past which nothing is drawn.
- **FBX:** Autodesk's widely used 3D exchange format.
- **ffmpeg:** A free command-line video tool. Turns our frames into a movie.
- **Field of view (FOV):** The angle the camera sees. `fovy` is the vertical one.
- **FK (Forward Kinematics):** Computing where the hand is from the joint angles.
- **Floating origin:** Shifting the world so the player stays near zero, for precision.
- **Floating point:** The computer's scientific notation. About 7 digits in 32 bits, about 16 in 64.
- **fps (frames per second):** How many images are drawn each second.
- **Fragment:** A candidate pixel produced by a triangle.
- **Frenet frame:** Axes along a curve taken from its bending direction. Flips where the bend reverses.
- **Front face:** The visible side of a triangle, decided by its winding.
- **Frustum:** The cut-off pyramid that a camera sees.

### G

- **GA (Geometric Algebra):** A system that unites vectors, areas, rotations and more under one product.
- **Gimbal lock:** The loss of a degree of freedom when two of three Euler axes line up.
- **GLM (OpenGL Mathematics):** A C++ math library modeled on GLSL.
- **GLSL (OpenGL Shading Language):** The shader language of OpenGL, also used with Vulkan.
- **glTF:** The Khronos Group's open format for 3D models and scenes.
- **Godot:** A free, open-source game engine. Right-handed, Y-up.
- **GPU (Graphics Processing Unit):** The chip that runs this guide's pipeline, massively in parallel.
- **Gram–Schmidt:** Making vectors perpendicular by subtracting overlaps, one after another.
- **Gribb–Hartmann method:** Reading the six frustum planes from the rows of a clip matrix.
- **Gyroscope:** A sensor or device that measures or holds orientation.

### H

- **Half-space:** Everything on one side of a plane.
- **Hamilton product:** The usual rule for multiplying quaternions, with $ij = k$.
- **Handedness:** Whether a coordinate system matches your right or left hand.
- **HLSL (High-Level Shading Language):** Direct3D's shader language.
- **Homogeneous coordinates:** Points written with an extra number $w$, so translation and perspective become matrices.

### I

- **ID buffer:** An image storing which object owns each pixel.
- **Identity:** The transform that does nothing.
- **IK (Inverse Kinematics):** Finding the joint angles that put the hand where you want it.
- **Index buffer:** A list of vertex numbers, so triangles can share corners.
- **Inertia, moment of:** How strongly an object resists being spun about an axis.
- **Intrinsic rotations:** Successive turns about the object's own moving axes.
- **Inverse bind matrix:** Takes a vertex from the bind pose into a joint's local space.
- **Inverse transpose:** The matrix that transforms normals correctly.

### J

- **Jacobian:** The matrix of how each output changes as each input is nudged. Used in robot IK.
- **Joint:** A node in a skeleton or arm that rotates.

### K

- **Khronos Group:** The industry group behind OpenGL, Vulkan and glTF.

### L

- **Lambert's cosine law:** Brightness falls with the cosine of the angle between surface normal and light.
- **Large World Coordinates:** Unreal Engine 5's 64-bit world positions.
- **LBS (Linear Blend Skinning):** Deforming a mesh with a weighted average of joint matrices.
- **Least squares:** Finding the best fit by minimizing squared errors.
- **Lerp (linear interpolation):** $(1-t)a + tb$.
- **Local space:** An object's own coordinates. Also *model* or *object* space.
- **Look-at:** Building a camera pose from an eye, a target and an up hint.

### M

- **Matplotlib:** Python's plotting library. Drew this guide's figures.
- **Matrix:** A grid of numbers that moves space. Its columns are where the axes land.
- **Metal:** Apple's graphics API.
- **MikkTSpace:** The standard algorithm for computing tangents, so normal maps match between tools.
- **Mipmaps:** Smaller, pre-averaged copies of a texture for distant surfaces.
- **Möller–Trumbore:** The standard fast ray–triangle test, from 1997.
- **Multisampling:** A GPU's cheaper way to smooth edges, testing coverage at several spots per pixel.

### N

- **NaN (Not a Number):** The result of an impossible operation such as 0/0. Spreads through everything it touches.
- **NDC (Normalized Device Coordinates):** The box from −1 to 1 in x and y after dividing by $w$.
- **Near plane:** The closest distance the camera draws. The most important setting for depth precision.
- **Nlerp:** Lerp two quaternions, then normalize. Same path as slerp, slightly uneven speed.
- **Node:** One item in a scene graph.
- **Normal:** A direction perpendicular to a surface.
- **Normal map:** A texture that stores directions, to fake surface detail.
- **Normalize:** Scale a vector to length 1.
- **NumPy:** Python's array library.

### O

- **OpenGL:** A long-lived cross-platform graphics API.
- **Origin:** The point $(0,0,0)$ of a space.
- **Orthographic projection:** A projection with no perspective. Far things stay the same size.
- **Orthonormal:** Mutually perpendicular and unit length.

### P

- **Path tracer:** A renderer that follows light along random bouncing rays.
- **Perspective-correct interpolation:** Dividing by $w$ before blending across a triangle, so textures don't bend.
- **PGA (Projective Geometric Algebra):** The flavor of geometric algebra suited to rigid motion.
- **Picking:** Working out which object is under the cursor.
- **Pivot:** The point a rotation or scale leaves alone.
- **Polar decomposition:** Splitting a matrix into its nearest rotation and a stretch.
- **Pole vector:** A hint for which way an elbow or knee points.

### Q

- **Quaternion:** Four numbers describing a rotation: $(\cos\frac\theta2, \sin\frac\theta2\,\hat{\mathbf{u}})$.

### R

- **Radian:** The natural unit of angle. $180° = \pi$.
- **Rasterizer:** Turns triangles into pixels.
- **Ray:** A start point and a direction.
- **Reversed-Z:** Storing 1 at near and 0 at far, which evens out depth precision.
- **Rigid transform:** Rotation and translation only. Keeps sizes and shapes.
- **Rodrigues' formula:** Builds a rotation from an axis and angle.
- **Roll, pitch, yaw:** Tilting, nodding and turning.
- **Rotation-minimizing frame:** Axes carried along a curve with no unnecessary twist. Also *Bishop* or *parallel transport* frame.
- **Rotor:** Geometric algebra's name for what a quaternion is.
- **Row vector:** A vector written horizontally, multiplied as $\mathbf{v}M$.
- **rpm (revolutions per minute):** Spin rate. Multiply by $2\pi/60$ for radians per second.

### S

- **Scene graph:** A tree of nodes, each positioned relative to its parent.
- **SciPy:** Python's scientific library. Our second opinion in the tests.
- **Screw motion:** A turn combined with a slide along the same axis.
- **Shader:** A small program run on the GPU for each vertex or pixel.
- **Shear:** A slant. What non-uniform scale does to a rotated child.
- **Signed distance:** Distance to a surface, positive on one side and negative on the other.
- **Signed volume:** A mesh's volume, negative if it's inside out.
- **Skeleton:** The hierarchy of joints that moves a character's mesh.
- **Skinning:** Moving a mesh with a skeleton.
- **Slab:** The space between two parallel planes. A box is three slabs' overlap.
- **Slerp (spherical linear interpolation):** Blending two rotations at constant speed.
- **Smoothstep:** $3t^2 - 2t^3$. Eases in and out.
- **Specular highlight:** The shiny spot where a surface mirrors a light.
- **Squad:** A smooth spline through several quaternions.
- **sRGB:** The standard way to store color, on a curve that suits human vision. Convert to linear before doing lighting math.
- **Supersampling:** Rendering larger, then averaging down, to smooth edges.
- **Sutherland–Hodgman:** The classic polygon clipping algorithm.
- **SVD (Singular Value Decomposition):** Splits any matrix into rotation, scale, rotation. Finds the nearest rotation.
- **Swizzle:** Rearranging components, such as $xyzw$ to $wxyz$.
- **SymPy:** Python's exact algebra library.

### T

- **Tangent space:** Axes built from the tangent, bitangent and normal at a surface point.
- **Tangent:** The surface direction in which texture coordinate $u$ increases. On a curve, the direction of travel.
- **Texel:** One pixel of a texture.
- **three.js:** A JavaScript library for 3D on the web.
- **Top-left rule:** The tie-breaker for which triangle owns a pixel on a shared edge.
- **Trace:** The sum of a matrix's diagonal.
- **Transpose:** A matrix flipped across its diagonal. The inverse, for rotations.
- **TRS (Translation, Rotation, Scale):** The standard recipe $M = TRS$.
- **Twist bones:** Extra joints that spread out a limb's twist.

### U

- **Unit vector:** A vector of length 1.
- **Unity:** A commercial game engine. Left-handed, Y-up.
- **Unproject:** Go from a pixel back to a 3D ray or point.
- **Unreal Engine:** Epic Games' engine. Left-handed, Z-up, centimeters.
- **uv:** A fast Python package and project tool, used to run our scripts.
- **UV coordinates:** Two numbers that place a surface point on a texture.

### V

- **Vector:** A direction with a length. No position.
- **Vertex:** A corner of a triangle, with its attached data.
- **Vertex shader:** The GPU program that transforms each vertex.
- **View matrix:** The inverse of the camera's world matrix.
- **Viewport:** The rectangle of pixels being drawn into.
- **Vulkan:** The Khronos Group's low-level graphics API. Its default Y points down.

### W

- **$w$:** The fourth coordinate. 1 for points, 0 for directions, and distance from the camera after our projection.
- **Watertight:** With no cracks. Said of meshes, and of ray tests that never slip between triangles.
- **WebGL, WebGPU:** Browser graphics APIs, older and newer.
- **WGSL (WebGPU Shading Language):** WebGPU's shader language.
- **Winding:** The order of a triangle's corners. Decides which side is the front.
- **World space:** The shared coordinates of the whole scene.

### Z

- **Z-buffer:** The nearest depth so far at every pixel.
- **Z-fighting:** Flicker where two surfaces are closer together than depth precision can tell.

## Appendix C: Where to Learn More

### Books

- **Fletcher Dunn and Ian Parberry, *3D Math Primer for Graphics and Game Development*, 2nd ed. (CRC Press, 2011).** The friendliest full-length book on exactly this subject. Its companion site is `gamemath.com`.
- **Eric Lengyel, *Foundations of Game Engine Development*, Volume 1: *Mathematics* (2016) and Volume 2: *Rendering* (2019).** Compact and precise, with a strong treatment of normals, planes and projection.
- **Tomas Akenine-Möller, Eric Haines and colleagues, *Real-Time Rendering*, 4th ed. (2018).** The field's reference book. Read the transforms chapter now and the rest over the next decade.
- **Christer Ericson, *Real-Time Collision Detection*.** Every ray, box, triangle and distance test you'll need, with careful attention to floating-point trouble.
- **Andrew J. Hanson, *Visualizing Quaternions*.** For when you want to really *see* them.
- **Gabriel Gambetta, *Computer Graphics from Scratch* (No Starch Press).** Builds a ray tracer and a rasterizer step by step. A natural follow-up to Part 5.
- **Eric Lengyel, *Projective Geometric Algebra Illuminated* (2024).** The deep end of Section 38.

### Free Online Reading

- ***Physically Based Rendering*** (`pbr-book.org`). The full text online, with real code for transforms and ray intersections, including robust versions.
- **Ray Tracing in One Weekend** (`raytracing.github.io`). Short, free and fun.
- **tinyrenderer** (`github.com/ssloy/tinyrenderer`). A software rasterizer course in the spirit of ours, in C++.
- **LearnOpenGL** (`learnopengl.com`). Clear tutorials on coordinate systems, cameras and normal mapping, with the API code to go with them.
- **Inigo Quilez's articles** (`iquilezles.org/articles`). Intersection and distance formulas for nearly any shape.
- **Nathan Reed, "Depth Precision Visualized"** (`reedbeta.com`). The pictures behind Section 14.

### Videos and Interactive

- **3Blue1Brown's quaternion videos,** and the interactive version made with Ben Eater at `eater.net/quaternions`. Drag a quaternion around and watch.
- **Freya Holmér, "The Beauty of Bézier Curves" and "The Continuity of Splines" (YouTube).** The best hour or two you can spend on curves.
- **quaternions.online.** A simple page for converting and viewing rotations.

### Official Docs

- **The glTF 2.0 specification (Khronos Group).** Short, readable, and a model of how to state conventions.
- **Your engine's own pages** on coordinate systems, rotation order and depth: Unity, Unreal, Godot, Blender and three.js all have them.
- **SciPy's `scipy.spatial.transform.Rotation`.** The best second opinion for rotation code.
- **MikkTSpace** (`mikktspace.com`). The tangent-space standard.

### The Original Papers

- Ken Shoemake, "Animating Rotation with Quaternion Curves" (SIGGRAPH 1985).
- Tomas Möller and Ben Trumbore, "Fast, Minimum Storage Ray/Triangle Intersection" (*Journal of Graphics Tools*, 1997).
- Ladislav Kavan and colleagues, "Skinning with Dual Quaternions" (I3D 2007).
- Wenping Wang and colleagues, "Computation of Rotation Minimizing Frames" (*ACM Transactions on Graphics*, 2008).
- Andreas Aristidou and Joan Lasenby, "FABRIK: A Fast, Iterative Solver for the Inverse Kinematics Problem" (*Graphical Models*, 2011).

### Communities

- **Computer Graphics Stack Exchange** for rendering math, and **Game Development Stack Exchange** for engine-shaped questions.
- **bivector.net** for geometric algebra.
- Your engine's own forum or Discord. Say which conventions you're using in the first line of your question, and you'll get better answers.

### Within the Series

*The "Pro Enough" Guide to Linear Algebra*, *Trigonometry*, *Calculus*, *Physics*, *Python*, *C*, *Rust*, *3D Printing & CAD*, *3D Modeling*, *Organic Modeling & Digital Sculpting* and *Modern GPU Design*

## Appendix D: Answers to the Try It Yourself Problems

The numbers here come from `code/answers.py`, using the guide's own library.

### Part 1

1. **(Section 1)** No. (a) Tipping away puts the screen face up with the top pointing away; the clockwise turn then swings the top to your right. Result: screen up, top to the right. (b) Turning first points the screen to your left; tipping then lays the top away from you. Result: screen facing left, top away. Same two turns, different poses.
2. **(Section 2)** (a) In front: the camera looks along −Z. (b) Along +X. (c) `[1. 0. 0.]`.
3. **(Section 3)** (a) $(2,0,0)\times(0,0,-2) = (0, 4, 0)$: up. (b) Swap $B$ and $C$ (reverse the winding). (c) Half of 4, so 2.
4. **(Section 4)** (a) Rows $(0,1,0)$, $(0,0,1)$, $(-1,0,0)$. (b) −1: the conversion mirrors, so reverse every triangle's winding. (c) Forward 3 m, right 1 m, up 0.5 m: $(1, 0.5, -3)$.
5. **(Section 5)** (a) $(0.6, 0.8/3, 0)$, normalized: $(0.914, 0.406, 0)$. (b) Steeper: 66° from level, up from 37°. Stretching a ramp vertically does that. (c) Same numbers.
6. **(Section 6)** (a) Translates by $(5, 6, 7)$. (b) Exactly the same thing. The two differences cancel. (c) You get the transpose, with the translation stuck in the bottom row. Add `.T`, or use `order="F"`.

### Part 2

7. **(Section 7)** The upper $3\times3$ is $\operatorname{diag}(-0.5, 0.5, -0.5)$, the last column is $(0, 3, -2, 1)$, and the bottom row is $(0,0,0,1)$.
8. **(Section 8)** (a) $T(1,0,0)\,S(3)\,T(-1,0,0)$. The point is 1 unit from the pivot, so it goes 3 units away, to $(4, 0, 0)$. (b) $R_y(\alpha)\,T(5,0,0)\,R_y(\beta)$. (c) The rightmost, $R_y(\beta)$: it happens first, about the moon's own center.
9. **(Section 9)** (a) $R_y(90°)$ sends $(x, y, z)$ to $(z, y, -x)$, so $(0.5, 0.6, -2)$ becomes $(-2, 0.6, -0.5)$. Add the car's position: $(8, 0.6, -0.5)$. (b) $(0, 0, -5)$: five meters ahead. (c) `m.transform_point(W, ...)` and `m.rigid_inverse(W)` agree.
10. **(Section 10)** (a) The identity with −5 in the Z translation. (b) $\mathbf{b} = (1,0,0)$, $\mathbf{r} = (0,0,-1)$, $\mathbf{u} = (0,1,0)$. (c) Right: its camera-space $x$ is +1.
11. **(Section 11)** (a) $g = 1$; NDC $(0.5, 0.25)$. (b) $2\arctan(\frac{16}{9}\tan30°) = 91.5°$, not 107°. (c) $A = \frac{n}{f-n}$, $B = \frac{nf}{f-n}$. Check: at $z=-n$ you get 1, and at $z=-f$ you get 0.
12. **(Section 12)** (a) $y_\text{clip} = 1.732$ and $w = -5$, so $y_\text{ndc} = -0.346$: a point *above* the camera's axis shows up in the *lower* half. That's why clipping comes before the divide. (b) Half of each $1280\times720$ pixel coordinate; NDC doesn't change. (c) World space, or any space joined to it by rigid transforms. Never clip or NDC.
13. **(Section 13)** (a) $u = \frac{0.5/6}{0.5/2 + 0.5/6} = 0.25$. (b) Then the naive method is exact. Facing a flat wall squarely, or an orthographic view, needs no correction. (c) Where $\frac{s}{w_1} = \frac{1-s}{w_0}$, so $s = \frac{w_1}{w_0 + w_1} = 0.9$: nearly all the way to the far end.
14. **(Section 14)** (a) Raising near improves it 10 times. Lowering far from 1000 to 200 gains about 0.004%. (b) $n/z$: 0.2 m, and 100 m. (c) $d = n/z$.

### Part 3

15. **(Section 15)** (a) $(0, 1, 0)$: the first and last terms vanish, leaving $\hat{\mathbf{u}}\times\mathbf{v}$. (b) 180°; 0°. (c) $\begin{pmatrix}0&1&0\\1&0&0\\0&0&-1\end{pmatrix}$. It swaps X and Y, and flips Z.
16. **(Section 16)** (a) $R_xR_z$ sends it to $(0,0,1)$; $R_zR_x$ sends it to $(0,1,0)$. (b) `np.allclose` returns `True`. (c) Don't. One rotation has several sets of angles. Compare quaternions or matrices.
17. **(Section 17)** (a) $(0.866, 0.5, 0, 0)$. (b) 60° about −Y, which is −60° about +Y. (c) $(h^2 - h^2, 0, 2h^2, 0) = (0, 0, 1, 0)$: 180° about Y, which is two 90° turns. (d) $(1, 0, 0, 0)$.
18. **(Section 18)** (a) 90° about Z. Its twin is $(0.7071, 0, 0, 0.7071)$. (b) As glTF, $x,y,z = 0, 0.7071, 0$ and $w = 0.7071$: 90° about Y. Read $w$-first it's 180° about $(1, 0, 1)/\sqrt2$. (c) $2\arccos(0.966) \approx 30°$. Ignore the sign.
19. **(Section 19)** (a) 30° about Y: $(0.966, 0, 0.259, 0)$. (b) Lerping gives 180°, facing backward. Slerp gives 0°. (c) $1 - e^{-5/60} = 8.0\%$ and $1 - e^{-5/30} = 15.4\%$. Two short frames: $1 - 0.920^2 = 15.4\%$.
20. **(Section 20)** (a) Translation $(7,0,0)$, scale 3 on every axis, rotation 90° about Z, no shear. (b) −1, so no rotation can do it. Our function reports scale $(-1, 1, 1)$ with a 180° rotation about Y. It's a valid answer, but not the "scale Z by −1" you may have started with: a mirror can be assigned to any axis. (c) Uniform scale commutes with rotation, so it can always be moved out of the way.
21. **(Section 21)** (a) 5 turns per second: $\boldsymbol\omega = (31.4, 0, 0)$ rad/s, and $v = \omega r = 9.42$ m/s. (b) 30°. (c) No. The body's Z axis stays within a fraction of a degree of where it started. Spin is stable about the largest and smallest axes, and unstable about the middle one.

### Part 4

22. **(Section 22)** (a) $\mathbf{n} = (0,1,0)$, $d = -2$; signed distance $-1 - 2 = -3$. (b) `None`: the hit is at $t = -5$, behind the start. (c) Yes: it's 0.4 from the segment.
23. **(Section 23)** (a) Miss: $b^2 - (\mathbf{m}\cdot\mathbf{m} - r^2) = 100 - 108 = -8$. (b) X: 2 to 4. Y: −1 to 1. The latest entry, 2, comes after the earliest exit, 1: miss. (c) 0.
24. **(Section 24)** (a) $(\frac13, \frac13, \frac13)$; $(\frac12, \frac12, 0)$. (b) $0.25\cdot10 + 0.25\cdot20 + 0.5\cdot40 = 27.5$. (c) Just outside the triangle, beyond corner $A$.
25. **(Section 25)** (a) $0.6\cdot1 + 0.8\cdot2 = 2.2$. (b) Keep: the worst distance is −1, and its radius is 2. (c) They're in world space and come from the camera's matrix, so they move when it does.
26. **(Section 26)** (a) $(0, 1, 0)$: along the bitangent. (b) $(0.2, 0.5, 0.9)$. (c) T flips to $(-1, 0, 0)$ and the sign becomes −1.
27. **(Section 27)** (a) $\cos(\theta/2) = 0.5$, so 120°. (b) It's 1 above the joint, so it swings to $(-1, 1, 0)$. (c) The two factors multiplied in the wrong order, or vertex joint numbers pointing at the wrong bones. In the bind pose every $S_j$ is the identity, which hides both.
28. **(Section 28)** (a) The first two terms vanish: $3(1-t)t^2 + t^3 = 3t^2 - 2t^3$. It's smoothstep. (b) $(9-1)/2 = 4$; halfway, 2.25. (c) It doesn't pass through its control points.
29. **(Section 29)** (a) $\cos\theta = (1.69 - 1 - 0.81)/1.8 = -0.0667$, so 93.8°. (b) 0.1 and 1.9. (c) Tip to 1.5, middle joint to 0.5, root to −0.5.

### Part 5

30. **(Section 30)** (a) 96: 24 sides of two triangles, plus 24 in each cap. (b) It stays positive, dropping from 6 to 4, or not changing at all if that triangle's plane passes through the origin. So "positive" isn't enough. A thorough check is that every edge is used once in each direction. (c) Compare against $\frac13\pi r^2h$ with 200 sides.
31. **(Section 31)** (a) $(0, 1.5, 1.3)$. (b) The forearm now points straight down: $(0, -0.8, 1)$, through the table. (c) The hand's Y axis (its length) points along world +X, its X axis along −Z, and its Z axis along −Y.
32. **(Section 32)** (a) $0.3/0.4 = 0.75$. (b) No. One weight is −0.3. (c) Old depths block new pixels: moving objects smear or vanish behind their own ghosts.
33. **(Section 33)** (a) $0.28 + 0.85\cdot0.5 = 0.705$. (b) Bumps read as dents and the scene looks eerie. We assume light comes from above. (c) Perspective gets more dramatic: near parts loom, far parts shrink.
34. **(Section 34)** (a) $(0, 0, -1)$. (b) No: we got 597. The misses are along object edges, where half a pixel changes the answer. (c) Skip nodes that aren't in the list of blocks.
35. **(Section 35)** (a) $\sqrt{1.9^2 - 0.05^2} = 1.899$ m. (b) The arm stretches out fully in the right direction and stops at about $(1.90, 0.13, 0)$. A real controller should report that it's out of reach. (c) No. Across a whole swing the joints differ by about half a degree at worst.
36. **(Section 36)** (a) The Euler-angle test fails. (b) The view-matrix test and the picking test both fail. (c) Nothing fails: this one slips through. A test that would catch it: nlerp from $q$ to the *negative* of a nearby quaternion, and check that the result stays close to $q$.

### Part 6

37. **(Section 37)** (a) About 131 km, where it jumps from 0.8 cm to 1.6 cm. (b) Half a meter. (c) 16777216: adding 1 does nothing, because the spacing there is 2.
38. **(Section 38)** (a) $r = (1,0,0,0)$, $d = (0, 1, 2, 3)$. (b) $r$ is unchanged and $d = (0,2,4,6)$: a translation by $(4, 8, 12)$, twice as far. (c) 60°, twice the angle between the mirrors.
39. **(Section 39)** (a) Centimeters read as meters, and Z-up data in a Y-up world. (b) The negative scale flipped the winding. Reverse the front-face setting for objects with a negative determinant. (c) The look-at's up hint became parallel to the aim direction. (d) Its $w$ is negative and nobody checked before dividing. (e) It's parented to the character's root, not the hand joint.
40. **(Section 40)** With $T = R_x(-90°)$ for the tip and $C = R_y(-90°)$ for the clockwise turn, "tip, then turn" is $CT$ and "turn, then tip" is $TC$. $CT$ sends the phone's top $(0,1,0)$ to $(1,0,0)$, your right. $TC$ sends it to $(0,0,-1)$, away from you. Your hands and the math agree.
