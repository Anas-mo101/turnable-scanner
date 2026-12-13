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


def is_closed(mesh):
    """Fast test: no open edges and every edge/vertex is manifold. (Open3D's is_watertight() also runs a
    self-intersection test that takes minutes on big meshes.)"""
    return bool(mesh.is_edge_manifold(allow_boundary_edges=False) and mesh.is_vertex_manifold())


def boundary_loops(triangles):
    """Directed boundary loops (a->b follows the winding of the triangle that owns the edge).
    The boundary edges are found with numpy (fast on meshes with hundreds of thousands of triangles)."""
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(t) == 0:
        return []
    ea = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    eb = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    N = int(t.max()) + 1
    bd = ~np.isin(eb * N + ea, ea * N + eb)                  # edge (a,b) has no opposite twin (b,a)
    directed = set(zip(ea[bd].tolist(), eb[bd].tolist()))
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
    si = mesh.is_self_intersecting() if len(t) <= 40000 else "not tested (large mesh)"
    print(f"   edge-manifold {mesh.is_edge_manifold()}, vertex-manifold {mesh.is_vertex_manifold()}, "
          f"open loops {len(boundary_loops(t))}, "
          f"self-intersecting {si}, closed and manifold {is_closed(mesh)}")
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


def poisson_close(mesh, depth=9, spacing=0.35, trim=0.0, verbose=True):
    """Watertight version of an open scan mesh (Z up, millimetres, platter at z = 0) via Poisson reconstruction.

    The scanned surface is resampled into an oriented point set; the open base loop is extended straight down
    to the platter and closed with a flat bottom (also as points); Poisson then returns a closed, manifold
    surface through all of it.  Smooth and always watertight (unlike patching holes triangle by triangle), at
    the price of ~0.1-0.3 mm of extra rounding on sharp edges, so keep the open mesh for measuring.
    """
    import cv2
    v = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)
    n_pts = int(min(900000, max(50000, mesh.get_surface_area() / spacing ** 2)))
    s = mesh.sample_points_uniformly(n_pts, use_triangle_normal=True)
    pts, nrm = [np.asarray(s.points)], [np.asarray(s.normals)]
    zmin = v[:, 2].min()
    for loop in boundary_loops(t):
        lp = v[loop]
        if lp[:, 2].mean() > zmin + 15.0 or len(lp) < 20:
            continue                                                  # only the base loop(s) are extended
        z0 = float(np.median(lp[:, 2]))
        xy = lp[:, :2]
        area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
        # wall from the loop down to z = 0, outward normals
        e = np.roll(xy, -1, axis=0) - xy
        out = np.stack([e[:, 1], -e[:, 0]], axis=1) * (1.0 if area > 0 else -1.0)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        zl = lp[:, 2]
        at_base = (zl < zl.min() + 0.5) & (np.roll(zl, -1) < zl.min() + 0.5)
        for a, b, o, ok in zip(xy, np.roll(xy, -1, axis=0), out, at_base):
            if not ok:
                continue                                              # loop climbs into a hole in the wall: Poisson fills that
            ln = np.linalg.norm(b - a)
            for u in np.arange(0, ln, spacing):
                p = a + (b - a) * (u / max(ln, 1e-9))
                for z in np.arange(0.0, z0, spacing):
                    pts.append(np.array([[p[0], p[1], z]]))
                    nrm.append(np.array([[o[0], o[1], 0.0]]))
        # flat bottom: rasterise the polygon
        lo = xy.min(0) - 1
        W, H = np.ceil((xy.max(0) + 1 - lo) / spacing).astype(int)
        img = np.zeros((H, W), np.uint8)
        cv2.fillPoly(img, [np.round((xy - lo) / spacing).astype(np.int32)], 1)
        yy, xx = np.nonzero(img)
        g = np.c_[lo[0] + xx * spacing, lo[1] + yy * spacing, np.zeros(len(xx))]
        pts.append(g)
        nrm.append(np.tile([0.0, 0.0, -1.0], (len(g), 1)))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(pts)))
    pcd.normals = o3d.utility.Vector3dVector(np.vstack(nrm))
    return poisson_from_points(pcd, depth, trim, verbose)


def poisson_from_points(pcd, depth=9, trim=0.0, verbose=True, keep_share=1.0):
    """Poisson surface from an oriented point cloud, cleaned: manifold, tiny holes patched, largest piece only
    (keep_share < 1: also every piece with at least that share of the largest one's triangles)."""
    m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth, scale=1.05, linear_fit=True)
    dens = np.asarray(dens)
    if trim > 0:
        m.remove_vertices_by_mask(dens < np.quantile(dens, trim))
    m.remove_degenerate_triangles()
    m.remove_duplicated_vertices()
    m.remove_non_manifold_edges()                                     # Poisson leaves a handful of these
    m.remove_unreferenced_vertices()
    for _ in range(8):                                                # patch the tiny holes that leaves
        loops = [lp for lp in boundary_loops(np.asarray(m.triangles)) if len(lp) <= 60]
        if not loops:
            break
        vv, tt = np.asarray(m.vertices), np.asarray(m.triangles)
        bad = np.zeros(len(vv), bool)
        for lp in loops:
            bad[lp] = True
        keep = ~bad[tt].any(axis=1)                                   # drop every triangle touching a tiny hole
        tt = tt[keep]
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(tt))
        m.remove_non_manifold_edges()
        tt = np.asarray(m.triangles).tolist()
        extra = []
        for lp in [lp for lp in boundary_loops(np.asarray(m.triangles)) if len(lp) <= 120]:
            if len(lp) == 3:
                tt.append([lp[0], lp[2], lp[1]])
                continue
            c = vv[lp].mean(0)
            extra.append(c)
            ci = len(vv) + len(extra) - 1
            for a_, b_ in zip(lp, lp[1:] + lp[:1]):
                tt.append([b_, a_, ci])
        vv = np.vstack([vv, np.array(extra)]) if extra else vv
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(np.array(tt)))
        m.remove_non_manifold_edges()
        m.remove_unreferenced_vertices()
    tri_cl, n_tri, _ = m.cluster_connected_triangles()
    tri_cl, n_tri = np.asarray(tri_cl), np.asarray(n_tri)
    m.remove_triangles_by_mask(n_tri[tri_cl] < keep_share * n_tri.max())
    m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    if verbose:
        print(f"   poisson closing: {len(m.vertices)} vertices, closed and manifold: {is_closed(m)}")
    return m
