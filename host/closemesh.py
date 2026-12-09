"""Make a scanned mesh watertight.

The mesh must be in the frame written by reconstruct.py: Z up, platter surface at z = 0.

Every open boundary loop is classified and closed:
  * base loop   (lowest loop, within `base_zone` of the platter): its wall is extended straight down to
                z = 0 (the object stands on the platter) and closed with a flat bottom (ear-clipped polygon).
  * cavity loop (a large, roughly horizontal loop higher up, e.g. the inside of a mug that the camera
                could not see to the bottom): the inner wall is extended straight down to
                z = floor and closed with a flat floor. The floor height is a guess: it cannot be seen.
  * anything else (small holes): filled with a fan of triangles from the loop's centre.

CLI:   python3 closemesh.py recon/mesh.ply [--floor 8] [--out recon/mesh_closed.ply]
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import open3d as o3d


def boundary_loops(triangles):
    """Directed boundary loops (a->b follows the winding of the triangle that owns the edge)."""
    directed = set()
    for a, b, c in triangles:
        directed.update(((a, b), (b, c), (c, a)))
    nxt = defaultdict(list)
    for a, b in directed:
        if (b, a) not in directed:
            nxt[a].append(b)
    loops, used = [], set()
    for start in list(nxt):
        if start in used:
            continue
        loop, cur = [start], start
        used.add(start)
        while True:
            cands = [n for n in nxt[cur] if n not in used or n == start]
            if not cands:
                break
            n = cands[0]
            if n == start:
                break
            loop.append(n)
            used.add(n)
            cur = n
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def earclip(p2):
    """Triangulate a simple polygon given as an (n, 2) array. Returns index triples (i, j, k) that keep the
    polygon's own traversal order, so the triangles are oriented the way the polygon is wound."""
    n = len(p2)
    area = 0.5 * np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])
    s = 1.0 if area > 0 else -1.0
    idx = list(range(n))
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        m = len(idx)
        clipped = False
        best, best_val = None, None
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = p2[i0], p2[i1], p2[i2]
            cr = cross(a, b, c) * s
            if cr <= 1e-12:                                  # reflex or flat vertex
                continue
            others = np.array([j for j in idx if j not in (i0, i1, i2)])
            if len(others):
                q = p2[others]
                d1 = (b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0])
                d2 = (c[0] - b[0]) * (q[:, 1] - b[1]) - (c[1] - b[1]) * (q[:, 0] - b[0])
                d3 = (a[0] - c[0]) * (q[:, 1] - c[1]) - (a[1] - c[1]) * (q[:, 0] - c[0])
                inside = (d1 * s >= 0) & (d2 * s >= 0) & (d3 * s >= 0)
                if inside.any():
                    continue
            # prefer the ear with the best-shaped triangle (largest area / longest side^2)
            side2 = max(np.sum((a - b) ** 2), np.sum((b - c) ** 2), np.sum((c - a) ** 2))
            val = cr / (side2 + 1e-18)
            if best is None or val > best_val:
                best, best_val = k, val
        if best is None:                                     # no valid ear: clip the flattest vertex
            best = int(np.argmax([cross(p2[idx[k - 1]], p2[idx[k]], p2[idx[(k + 1) % m]]) * s for k in range(m)]))
        k = best
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % m]))
        idx.pop(k)
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def signed_volume(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def close_mesh(mesh, floor=8.0, base_zone=15.0, big_loop=20.0, scale=1.0, verbose=True):
    """Return a closed copy of `mesh`. Distances (floor, base_zone, big_loop) are in mm; `scale` is
    mesh units per mm (1.0 if the mesh is in mm, 0.001 if in metres)."""
    V = [p for p in np.asarray(mesh.vertices)]
    C = [c for c in np.asarray(mesh.vertex_colors)] if mesh.has_vertex_colors() else None
    T = [tuple(t) for t in np.asarray(mesh.triangles)]
    floor, base_zone, big_loop = floor * scale, base_zone * scale, big_loop * scale

    loops = boundary_loops(T)
    if verbose:
        print(f"   {len(loops)} open boundary loop(s)")
    if not loops:
        return mesh
    zmin = min(np.asarray(V)[l, 2].min() for l in loops)

    def add_vertex(p, c):
        V.append(np.asarray(p, dtype=float))
        if C is not None:
            C.append(np.asarray(c, dtype=float))
        return len(V) - 1

    def vcol(i):
        return C[i] if C is not None else None

    def extrude_and_cap(loop, z_target):
        """Vertical wall from the loop down (or up) to z_target, then a flat polygon cap."""
        new = [add_vertex([V[i][0], V[i][1], z_target], vcol(i)) for i in loop]
        n = len(loop)
        for k in range(n):
            a, b = loop[k], loop[(k + 1) % n]
            a2, b2 = new[k], new[(k + 1) % n]
            T.append((b, a, a2))
            T.append((b, a2, b2))
        rev = new[::-1]                                      # traversal b'->a' closes the a'->b' edges
        for i, j, k in earclip(np.asarray([V[x][:2] for x in rev])):
            T.append((rev[i], rev[j], rev[k]))

    def cap(loop):
        if len(loop) == 3:                                   # a triangular hole: just one triangle
            T.append((loop[0], loop[2], loop[1]))
            return
        pts = np.asarray([V[i] for i in loop])
        cols = np.asarray([C[i] for i in loop]) if C is not None else None
        ctr = add_vertex(pts.mean(axis=0), cols.mean(axis=0) if cols is not None else None)
        n = len(loop)
        for k in range(n):
            T.append((ctr, loop[(k + 1) % n], loop[k]))

    for loop in sorted(loops, key=len, reverse=True):
        pts = np.asarray([V[i] for i in loop])
        size = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        flat = np.ptp(pts[:, 2]) < 0.35 * max(size, 1e-9)
        lowest = pts[:, 2].min()
        kind = "small hole"
        if size >= big_loop and flat and lowest <= zmin + base_zone:
            kind = "base"
            extrude_and_cap(loop, 0.0)
        elif size >= big_loop and flat:
            kind = "cavity"
            extrude_and_cap(loop, floor)
        else:
            cap(loop)
        if verbose:
            print(f"   {kind:10s}: {len(loop):4d} vertices, {size / scale:5.1f} mm across, "
                  f"z {pts[:, 2].min() / scale:5.1f}..{pts[:, 2].max() / scale:5.1f} mm")

    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V)),
                                    o3d.utility.Vector3iVector(np.asarray(T, dtype=np.int32)))
    if C is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(C), 0, 1))
    if signed_volume(np.asarray(out.vertices), np.asarray(out.triangles)) < 0:   # inside out: flip
        out.triangles = o3d.utility.Vector3iVector(np.asarray(out.triangles)[:, ::-1].copy())
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    out = repair_self_intersections(out, verbose=verbose)
    out.compute_vertex_normals()
    return out


def repair_self_intersections(mesh, rounds=4, verbose=True):
    """Remove triangles that cut through each other and re-fill the holes that leave (best-fit-plane ear clipping)."""
    for r in range(rounds):
        pairs = np.asarray(mesh.get_self_intersecting_triangles())
        if len(pairs) == 0:
            return mesh
        bad = np.unique(pairs.ravel())
        V = np.asarray(mesh.vertices)
        T = np.asarray(mesh.triangles)
        # also remove the neighbouring triangles (more rings each round) so the refill is a different surface
        bad_mask = np.zeros(len(T), bool)
        bad_mask[bad] = True
        for _ in range(r + 1):
            touched = np.zeros(len(V), bool)
            touched[T[bad_mask].ravel()] = True
            bad_mask |= touched[T].any(axis=1)
        keep = ~bad_mask
        bad = np.where(bad_mask)[0]
        T = [tuple(t) for t in T[keep]]
        newT = []
        for loop in boundary_loops(T):
            pts = V[loop]
            if len(loop) == 3:
                newT.append((loop[0], loop[2], loop[1]))
                continue
            centre = pts.mean(axis=0)
            _, _, vt = np.linalg.svd(pts - centre)           # best-fit plane
            p2 = (pts - centre) @ vt[:2].T
            rev = loop[::-1]
            tri = earclip(p2[::-1])
            if len(tri) != len(loop) - 2:
                tri = []
            for i, j, k in tri:
                newT.append((rev[i], rev[j], rev[k]))
        out = o3d.geometry.TriangleMesh(mesh.vertices, o3d.utility.Vector3iVector(np.asarray(T + newT, dtype=np.int32)))
        if mesh.has_vertex_colors():
            out.vertex_colors = mesh.vertex_colors
        out.remove_degenerate_triangles()
        out.remove_unreferenced_vertices()
        mesh = out
        if verbose:
            print(f"   repair round {r + 1}: removed {len(bad)} intersecting triangles and refilled the holes")
    mesh.compute_vertex_normals()
    return mesh


def report(mesh, scale=1.0):
    v, t = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    print(f"   edge-manifold {mesh.is_edge_manifold()}, vertex-manifold {mesh.is_vertex_manifold()}, "
          f"open loops {len(boundary_loops([tuple(x) for x in t]))}, "
          f"self-intersecting {mesh.is_self_intersecting()}, watertight {mesh.is_watertight()}")
    vol = signed_volume(v, t) / scale ** 3
    print(f"   volume {vol / 1000:.1f} cm^3")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--out", help="output mesh (.ply); an .stl is written next to it")
    ap.add_argument("--floor", type=float, default=8.0, help="floor height of hidden cavities, mm (default 8)")
    ap.add_argument("--units", choices=["mm", "m"], default="mm", help="units of the input mesh")
    args = ap.parse_args()
    scale = 1.0 if args.units == "mm" else 0.001
    mesh = o3d.io.read_triangle_mesh(args.mesh)
    print("input:")
    report(mesh, scale)
    closed = close_mesh(mesh, floor=args.floor, scale=scale)
    print("result:")
    report(closed, scale)
    out = args.out or os.path.splitext(args.mesh)[0] + "_closed.ply"
    o3d.io.write_triangle_mesh(out, closed)
    o3d.io.write_triangle_mesh(os.path.splitext(out)[0] + ".stl", closed)
    print("wrote", out)


if __name__ == "__main__":
    main()
