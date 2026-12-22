# Math3DPE — The "Pro Enough" Guide to 3D Math & Transformations

A friendly, practical, zero-gatekeeping guide to the math behind 3D graphics, games and robots: coordinate systems, transforms, cameras, quaternions, ray casts and inverse kinematics, with every matrix and number checked by code.

## Files in This Repository

- **[`pro-enough-3d-math-guide.md`](pro-enough-3d-math-guide.md)** — Full Markdown source (with Mermaid diagrams, tables, and exercises).
- **[`pro-enough-3d-math-guide.html`](pro-enough-3d-math-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-3d-math-guide.pdf`](pro-enough-3d-math-guide.pdf)** — Ready-to-share PDF version.
- **[`code/`](code/)** — The guide's math library (`pe3d.py`), software rasterizer (`raster.py`), robot arm project (`gofer.py`), tests, and the scripts that check the guide's code blocks and answers.
- **[`figures/`](figures/)** — SVG figures and `make_figures.py`, the script that regenerates them.

## What's Inside

1. **Part 1: Spaces, Points and Conventions** — The conventions used throughout, handedness and up-axes across glTF, Blender, Godot, Unity and Unreal, points vs. vectors vs. normals, and rows, columns and memory layout.
2. **Part 2: Building Transforms, From Model to Pixel** — The 4×4 matrix, order and pivots, hierarchies, the view and projection matrices derived, one vertex followed to the screen, perspective-correct interpolation, and depth precision with reversed-Z.
3. **Part 3: Rotation, Done Properly** — Rodrigues' formula, Euler angles and gimbal lock, quaternions, slerp and nlerp, decomposition and shear, and angular velocity.
4. **Part 4: The Geometry Toolbox** — Rays, planes, spheres, boxes and triangles, frustum culling, normal mapping, skinning, curves, and inverse kinematics.
5. **Part 5: Project Gofer** — A software renderer and a robot arm that reaches for whatever you click, built with NumPy alone.
6. **Part 6: When It Goes Wrong, and Where to Go Next** — Floating-point trouble and large worlds, dual quaternions and geometric algebra, and the playbook "My Object Is Inside Out, Mirrored, or on the Moon."
7. **Appendix A:** The "Pro Enough" 3D Math Cheat Sheet.
8. **Appendix B:** A–Z Glossary.
9. **Appendix C:** Where to Learn More.
10. **Appendix D:** Answers to the Try It Yourself Problems.

## Run the Code

```bash
uv run --no-project --with numpy --with scipy python code/test_pe3d.py
uv run --no-project --with numpy python code/gofer.py
uv run --no-project --with numpy --with scipy --with sympy python code/check_guide.py
```

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-3d-math-guide.md
```

Regenerate the figures with `uv run --no-project --with numpy --with matplotlib python figures/make_figures.py`.

## Read It Online

The latest edition of every guide in the series is at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-3d-math-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
