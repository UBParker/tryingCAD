"""Draw bump layers with matplotlib, headless or inline.

The solids are tessellated from the build123d model and drawn with matplotlib's
3D toolkit in an orthographic view. Matplotlib sorts polygons by average depth,
which gets transparent boxes with opaque contents wrong, so the draw order is
set by hand instead: underfill faces pointing away from the viewer, then the
bumps from far to near (each with its back faces culled), then underfill faces
pointing toward the viewer. For a box with opaque objects inside, that order
composites correctly.

Used by scripts/render_gallery.py.
"""

from __future__ import annotations

import numpy as np
from build123d import GeomType
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from prochw.bumps import generate_bump_layer

COPPER = np.array([0.78, 0.45, 0.24])
UNDERFILL = np.array([0.55, 0.70, 0.86])
UNDERFILL_ALPHA = 0.28
EDGE = (0.25, 0.35, 0.45)
LIGHT = np.array([-0.5, -0.8, 1.0]) / np.linalg.norm([-0.5, -0.8, 1.0])


def eye_vector(elev: float, azim: float) -> np.ndarray:
    """Unit vector from the scene toward the viewer, matching view_init."""
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def triangles(shape, tol: float) -> np.ndarray:
    """Tessellate a build123d shape into an (n, 3, 3) array of triangles."""
    verts, tris = shape.tessellate(tol, 0.15)
    v = np.array([[p.X, p.Y, p.Z] for p in verts])
    return v[np.array(tris)]


def outward_normals(tris: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Unit normals of a convex solid's triangles, flipped to point away from its centre."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    flip = np.einsum("ij,ij->i", n, tris.mean(axis=1) - centre) < 0
    n[flip] *= -1
    return n


def shade(normals: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Lambert shading with an ambient floor, one RGB per triangle."""
    lam = np.clip(normals @ LIGHT, 0, 1)
    return np.clip(base[None, :] * (0.55 + 0.6 * lam[:, None]), 0, 1)


def draw_patch(
    ax, params, elev: float, azim: float, bar_fontsize: float = 10, zoom: float = 1.0
) -> None:
    layer = generate_bump_layer(params)
    p, h = params.pitch_um, params.height_um
    w, d = params.cols * p, params.rows * p
    eye = eye_vector(elev, azim)
    tol = params.diameter_um / 80
    z = 0  # explicit zorder, increasing in draw order

    # Outer faces of the underfill block, split by which way they face. The hole
    # walls are skipped: they coincide with the bump sides, which are opaque.
    # Round holes have cylindrical walls; polygonal holes have planar walls, which
    # are recognised by not lying on the block's outer planes.
    def on_block_boundary(face) -> bool:
        c = face.center()
        return any(
            abs(v - b) < 1e-6 for v, bounds in ((c.X, (0, w)), (c.Y, (0, d)), (c.Z, (0, h)))
            for b in bounds
        )

    back_faces, front_faces = [], []
    for face in layer.underfill.faces():
        if face.geom_type != GeomType.PLANE or not on_block_boundary(face):
            continue
        n = np.array(tuple(face.normal_at()))
        tris = triangles(face, tol)
        colour = np.append(shade(n[None, :], UNDERFILL)[0], UNDERFILL_ALPHA)
        (front_faces if n @ eye > 0 else back_faces).append((tris, colour))

    def add_faces(faces):
        nonlocal z
        for tris, colour in faces:
            ax.add_collection3d(
                Poly3DCollection(tris, facecolors=[colour], edgecolors="none",
                                 linewidths=0, zorder=z)
            )
            z += 1

    corners = np.array([[x, y, zz] for zz in (0, h) for y in (0, d) for x in (0, w)], float)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    centre = corners.mean(axis=0)
    # An edge is hidden if both faces meeting at it point away; approximate by
    # whether its midpoint lies on the far side of the box centre.
    back_edges = [corners[list(e)] for e in edges
                  if (corners[list(e)].mean(axis=0) - centre) @ eye < -1e-9]
    front_edges = [corners[list(e)] for e in edges
                   if (corners[list(e)].mean(axis=0) - centre) @ eye >= -1e-9]

    add_faces(back_faces)
    ax.add_collection3d(Line3DCollection(back_edges, colors=[EDGE + (0.35,)],
                                         linewidths=0.6, zorder=z))
    z += 1

    bumps = sorted(layer.bumps.solids(), key=lambda s: np.array(tuple(s.center())) @ eye)
    for bump in bumps:
        c = np.array(tuple(bump.center()))
        tris = triangles(bump, tol)
        n = outward_normals(tris, c)
        visible = n @ eye > 0
        ax.add_collection3d(
            # Edges in the face colour hide the antialiasing seams between triangles.
            Poly3DCollection(tris[visible], facecolors=shade(n[visible], COPPER),
                             edgecolors=shade(n[visible], COPPER), linewidths=0.4,
                             zorder=z)
        )
        z += 1

    add_faces(front_faces)
    ax.add_collection3d(Line3DCollection(front_edges, colors=[EDGE + (0.8,)],
                                         linewidths=0.8, zorder=z))
    z += 1

    # Scale bar along the front x edge, just outside the block.
    bar = max(10.0, 10.0 * round(w / 2 / 10.0))
    off = -0.10 * max(w, d)
    ax.plot([0, bar], [off, off], [0, 0], color="black", lw=1.8, zorder=z)
    ax.plot([0, 0], [off * 0.8, off * 1.2], [0, 0], color="black", lw=1.8, zorder=z)
    ax.plot([bar, bar], [off * 0.8, off * 1.2], [0, 0], color="black", lw=1.8, zorder=z)
    ax.text(bar / 2, off * 1.7, 0, f"{bar:.0f} µm", ha="center", va="top",
            fontsize=bar_fontsize, zorder=z)

    ax.set_xlim(0, w)
    ax.set_ylim(off * 1.7, d)
    ax.set_zlim(0, h)
    ax.set_box_aspect((w, d - off * 1.7, h), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    # The 3D axes clip to a square inside their cell; a wide block can poke past it.
    for artist in [*ax.collections, *ax.lines, *ax.texts]:
        artist.set_clip_on(False)


def label(params) -> str:
    if params.sides is None:
        size = f"diameter {params.diameter_um:.1f} µm"
    else:
        size = f"{params.sides} sides, corner to corner {params.diameter_um:.1f} µm"
    return (
        f"pitch {params.pitch_um:.1f} µm, {size}\n"
        f"height {params.height_um:.1f} µm, square {params.rows} × {params.cols}"
    )
