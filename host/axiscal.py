"""Turntable axis calibration from the scan itself.

The old objective used nearest-neighbour distances between sparse point sets, which mostly measures how
densely the points were sampled.  This one uses dense clouds with surface normals and point-to-plane
residuals, a robust loss, a coarse search for the starting point (the clicked guess can be centimetres off
when the click lands in a cavity), and an ICP-style loop for the fine fit.

Unknowns: axis position (2, in the platter plane) and axis tilt (2).  The rotation direction is decided by
trying both and comparing the final residuals.
"""
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def normalize(v):
    return v / np.linalg.norm(v)


def rodrigues(axis, angle):
    k = normalize(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def plane_basis(n):
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = normalize(np.cross(n, ref))
    return e1, np.cross(n, e1)


def depth_normals(P, V, max_jump=0.012):
    """Per-pixel surface normals (camera coordinates, pointing at the camera) from a point image."""
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    ok = V.copy()
    for sh in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ok &= np.roll(V, sh, axis=(0, 1))
    ok &= (np.abs(dx[..., 2]) < max_jump) & (np.abs(dy[..., 2]) < max_jump)
    ok[0, :] = ok[-1, :] = False
    ok[:, 0] = ok[:, -1] = False
    n = np.cross(dx, dy)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    flip = np.sum(n * P, axis=-1) > 0                      # make it face the camera
    n[flip] *= -1
    ok &= ln[..., 0] > 0
    return n, ok


def make_cloud(P, normals, mask, voxel=0.002, max_points=6000, rng=None):
    pts, nrm = P[mask], normals[mask]
    if len(pts) < 100:
        return pts, nrm
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.normals = o3d.utility.Vector3dVector(nrm)
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    if len(pcd.points) > 50:
        lab = np.array(pcd.cluster_dbscan(eps=voxel * 4, min_points=15))
        if lab.size and lab.max() >= 0:
            pcd = pcd.select_by_index(np.where(lab == np.bincount(lab[lab >= 0]).argmax())[0])
    pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
    if len(pts) > max_points:
        sel = (rng or np.random.default_rng(0)).choice(len(pts), max_points, replace=False)
        pts, nrm = pts[sel], nrm[sel]
    return pts, nrm


def axis_params(x, n0, c0):
    e1, e2 = plane_basis(n0)
    return normalize(n0 + x[2] * e1 + x[3] * e2), c0 + x[0] * e1 + x[1] * e2


class Calibrator:
    def __init__(self, clouds, normals, thetas, offsets, gate=0.008):
        self.pts, self.nrm, self.th = clouds, normals, thetas
        self.trees = [cKDTree(c) for c in clouds]
        n = len(clouds)
        self.pairs = [(i, (i + k) % n) for i in range(n) for k in offsets]
        self.gate = gate
        rng = np.random.default_rng(1)
        self.sub = [rng.choice(len(c), min(len(c), 700), replace=False) for c in clouds]   # cheap subsets for the grid search

    def correspondences(self, n, c, sign, pairs, cheap=False):
        out = []
        for i, j in pairs:
            R = rodrigues(n, sign * (self.th[i] - self.th[j]))
            sj = self.sub[j] if cheap else slice(None)
            moved = (self.pts[j][sj] - c) @ R.T + c
            mn = self.nrm[j][sj] @ R.T
            d, idx = self.trees[i].query(moved)
            ok = (d < self.gate) & (np.sum(mn * self.nrm[i][idx], axis=1) > 0.7)
            out.append((i, j, idx, ok, sj))
        return out

    def residuals(self, x, n0, c0, sign, corr):
        n, c = axis_params(x, n0, c0)
        res = []
        for i, j, idx, ok, sj in corr:
            if not ok.any():
                continue
            R = rodrigues(n, sign * (self.th[i] - self.th[j]))
            moved = (self.pts[j][sj][ok] - c) @ R.T + c
            q = idx[ok]
            res.append(np.sum((moved - self.pts[i][q]) * self.nrm[i][q], axis=1))
        return np.concatenate(res) if res else np.zeros(1)

    def score(self, n, c, sign, pairs, trunc=0.006, cheap=False):
        """Robust mean squared point-to-plane residual (clipped) and the matched fraction."""
        corr = self.correspondences(n, c, sign, pairs, cheap)
        r = self.residuals(np.zeros(4), n, c, sign, corr)
        used = sum(int(c_[3].sum()) for c_ in corr)
        total = sum(len(c_[3]) for c_ in corr)
        return float(np.mean(np.minimum(r ** 2, trunc ** 2))) + (1 - used / total) * trunc ** 2

    def refine(self, n0, c0, sign, iters=8, verbose=False):
        x = np.zeros(4)
        for it in range(iters):
            n, c = axis_params(x, n0, c0)
            corr = self.correspondences(n, c, sign, self.pairs)
            fit = least_squares(self.residuals, x, args=(n0, c0, sign, corr), loss="soft_l1", f_scale=0.0015,
                                x_scale=[0.005, 0.005, 0.02, 0.02], max_nfev=30)
            step = np.abs(fit.x - x)
            x = fit.x
            if verbose:
                print(f"      iter {it}: moved {step[:2].max() * 1000:.2f} mm / {step[2:].max():.4f} tilt")
            if step[:2].max() < 2e-5 and step[2:].max() < 1e-4:
                break
        n, c = axis_params(x, n0, c0)
        corr = self.correspondences(n, c, sign, self.pairs)
        r = self.residuals(np.zeros(4), n, c, sign, corr)
        inl = np.abs(r) < 0.004
        rms = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("nan")
        return n, c, rms, float(inl.mean())

    def run(self, n0, c0, search_mm=90.0, step_mm=9.0):
        e1, e2 = plane_basis(n0)
        sub = [p for p in self.pairs if p[0] % 4 == 0]
        grid = np.arange(-search_mm, search_mm + 1e-6, step_mm) / 1000.0
        best = None
        for sign in (+1, -1):
            cand = []
            for a in grid:
                for b in grid:
                    c = c0 + a * e1 + b * e2
                    cand.append((self.score(n0, c, sign, sub, cheap=True), a, b))
            cand.sort()
            for s, a, b in cand[:3]:                           # refine the three best basins
                n, c, rms, frac = self.refine(n0, c0 + a * e1 + b * e2, sign)
                # refine() returns axis in absolute terms; score it on the full pair set
                full = self.score(n, c, sign, self.pairs)
                if best is None or full < best[0]:
                    best = (full, sign, n, c, rms, frac)
            print(f"   direction {sign:+d}: best robust cost {min(cand)[0] * 1e6:.2f} (grid)  ->  "
                  f"{best[0] * 1e6:.2f} so far")
        full, sign, n, c, rms, frac = best
        other = self.score(n, c, -sign, self.pairs)
        ratio = other / full if full > 0 else float("inf")
        return n, c, sign, rms, frac, ratio
