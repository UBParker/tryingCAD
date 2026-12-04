"""Draw bump layers with matplotlib, headless or inline.

The solids are tessellated from the build123d model and drawn with matplotlib's
3D toolkit in an orthographic view. Matplotlib sorts polygons by average depth,
which gets transparent boxes with opaque contents wrong, so the draw order is
set by hand instead: underfill faces pointing away from the viewer, then the
bumps from far to near (each with its back faces culled), then underfill faces
pointing toward the viewer. For a box with opaque objects inside, that order
composites correctly.

Also 2D helpers for top views and slices: pillar outlines and chords.
Used by scripts/render_gallery.py and notebooks/octagon_columns.ipynb.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from build123d import GeomType, Pos
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from prochw.bumps import bump_centres, cross_section_vertices, generate_bump_layer

COPPER = np.array([0.78, 0.45, 0.24])
SOLDER_GREY = np.array([0.90, 0.88, 0.85])
MATERIAL_COLOURS = {"copper": COPPER, "solder": SOLDER_GREY}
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


def add_shaded_solid(ax, solid, eye: np.ndarray, tol: float, zorder: int,
                     base: np.ndarray = COPPER) -> None:
    """Draw one convex solid, opaque and Lambert-shaded, with its back faces culled."""
    c = np.array(tuple(solid.center()))
    tris = triangles(solid, tol)
    n = outward_normals(tris, c)
    visible = n @ eye > 0
    ax.add_collection3d(
        # Edges in the face colour hide the antialiasing seams between triangles.
        Poly3DCollection(tris[visible], facecolors=shade(n[visible], base),
                         edgecolors=shade(n[visible], base), linewidths=0.4,
                         zorder=zorder)
    )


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

    # Every bump segment is a convex solid; each is coloured by its material.
    # Without caps or pads this is one copper solid per bump, as before.
    pieces = [
        (solid, MATERIAL_COLOURS[name])
        for name, shape in layer.materials.items()
        if name != "underfill"
        for solid in shape.solids()
    ]
    pieces.sort(key=lambda sc: np.array(tuple(sc[0].center())) @ eye)
    for bump, base in pieces:
        add_shaded_solid(ax, bump, eye, tol, zorder=z, base=base)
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


def draw_column(ax, params, elev: float, azim: float, zoom: float = 1.0) -> None:
    """One pillar of ``params`` on its own, centred on the origin in x and y.

    Only the first bump is drawn and the underfill is left out. The axes keep
    equal scale in x, y and z, so the pillar's proportions are true.
    """
    single = dataclasses.replace(params, rows=1, cols=1)
    bump = generate_bump_layer(single).bumps.solids()[0]
    p, h = single.pitch_um, single.height_um
    bump = Pos(-p / 2, -p / 2, 0) * bump
    add_shaded_solid(ax, bump, eye_vector(elev, azim), single.diameter_um / 80, zorder=0)
    r = single.diameter_um / 2
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_zlim(0, h)
    ax.set_box_aspect((2 * r, 2 * r, h), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_proj_type("ortho")
    ax.set_axis_off()


def draw_outlines(ax, params, **kwargs) -> list:
    """Top-view outline of every pillar of ``params`` in model coordinates (x, y).

    The outline is the exact cross-section from ``cross_section_vertices``.
    Keyword arguments go to ``matplotlib.patches.Polygon``; returns the patches.
    """
    style = {"fill": False, "edgecolor": "black", "linewidth": 1.0}
    style.update(kwargs)
    shape = cross_section_vertices(params.diameter_um, params.sides)
    patches = []
    for x, y in bump_centres(params):
        patch = Polygon(shape + (x, y), closed=True, **style)
        ax.add_patch(patch)
        patches.append(patch)
    return patches


def chord_half_width(diameter_um: float, sides: int | None, dy: float) -> float:
    """Half the width of the cross-section along x on the line at offset ``dy`` from its centre.

    Zero when the line misses the pillar. Used to draw pillar edges on a
    vertical slice parallel to x.
    """
    r = diameter_um / 2
    if sides is None:
        return float(np.sqrt(max(r * r - dy * dy, 0.0)))
    v = cross_section_vertices(diameter_um, sides)
    xs = []
    for (x0, y0), (x1, y1) in zip(v, np.roll(v, -1, axis=0)):
        if (y0 - dy) * (y1 - dy) <= 0 and y0 != y1:
            xs.append(x0 + (dy - y0) * (x1 - x0) / (y1 - y0))
    return float(max(xs)) if xs else 0.0
