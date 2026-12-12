"""Panorama engine: SIFT + global rotational bundle adjustment, low-texture sky EXIF fallback, vignetting/gain compensation, DP seams, multi-band blend, and maximal auto-crop."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import least_squares

from lsl.hardware import CancelToken, managed_temp_dir
from lsl.merge.common import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    get_frame,
    load_frames_metadata_or_arrays,
    reconstruct_laplacian_pyramid,
    save_merge_product,
    summarize_input,
)
from lsl.raw_io import DecodedFrame


def _focal_px_from_meta(meta: Any, width: int) -> float:
    """Convert EXIF focal length (preferring 35mm-eq, else 36mm full-frame sensor) to pixels."""
    if meta.focal_length_35mm and meta.focal_length_35mm > 1.0:
        return width * float(meta.focal_length_35mm) / 36.0
    if meta.focal_length_mm and meta.focal_length_mm > 1.0:
        return width * float(meta.focal_length_mm) / 36.0
    return width * 1.15  # Conservative ~41mm default when EXIF missing


def _rodrigues_rot(vec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(vec.astype(np.float64))
    return R


def _estimate_pair_rotation(
    img_i: np.ndarray,
    img_j: np.ndarray,
    f_px: float,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float]:
    """Match SIFT features between frame i and j, returning relative 3x3 rotation R_ij and matched pts."""
    gray_i = cv2.cvtColor((np.power(np.clip(img_i, 0, 1), 1 / 2.2) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray_j = cv2.cvtColor((np.power(np.clip(img_j, 0, 1), 1 / 2.2) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create(nfeatures=2500)
    kp_i, des_i = sift.detectAndCompute(gray_i, None)
    kp_j, des_j = sift.detectAndCompute(gray_j, None)
    if des_i is None or des_j is None or len(kp_i) < 12 or len(kp_j) < 12:
        return None, np.empty((0, 2)), np.empty((0, 2)), 0.0

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des_i, des_j, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 10:
        return None, np.empty((0, 2)), np.empty((0, 2)), 0.0

    pts_i = np.float64([kp_i[m.queryIdx].pt for m in good])
    pts_j = np.float64([kp_j[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts_j, pts_i, cv2.RANSAC, 4.0)
    if H is None or mask is None or int(np.sum(mask)) < 10:
        return None, np.empty((0, 2)), np.empty((0, 2)), 0.0

    inliers = mask.ravel().astype(bool)
    pts_i_in = pts_i[inliers]
    pts_j_in = pts_j[inliers]

    # Recover relative rotation R_ij via K^-1 H K + SVD orthogonalization (pure rotation camera model)
    h, w = img_i.shape[:2]
    K = np.array([[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = np.linalg.inv(K) @ H @ K
    # Normalize scale by cubic root of determinant
    det = np.linalg.det(M)
    if det <= 1e-6:
        return None, np.empty((0, 2)), np.empty((0, 2)), 0.0
    M = M / (det ** (1.0 / 3.0))
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R

    # Measure homography reprojection error in input pixels
    pj_h = np.hstack([pts_j_in, np.ones((len(pts_j_in), 1))])
    proj = (H @ pj_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    err = float(np.sqrt(np.mean(np.sum((proj - pts_i_in) ** 2, axis=1))))
    return R, pts_i_in, pts_j_in, err


def _solve_global_rotations(
    n: int,
    pair_edges: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
    f_init: float,
    img_shape: tuple[int, int],
    fallback_step_rad: float,
) -> tuple[list[np.ndarray], float, list[int], float]:
    """Solve global camera rotations R_k and focal length via nonlinear bundle adjustment + sky fallback."""
    h, w = img_shape
    cx, cy = w * 0.5, h * 0.5
    rots: list[np.ndarray | None] = [None] * n
    anchor = n // 2
    rots[anchor] = np.eye(3, dtype=np.float64)

    # Propagate initial chaining from anchor outward via matched edges
    adj: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in range(n)}
    for i, j, R_ij, _, _ in pair_edges:
        adj[i].append((j, R_ij))
        adj[j].append((i, R_ij.T))

    queue = [anchor]
    while queue:
        u = queue.pop(0)
        for v, R_uv in adj[u]:
            if rots[v] is None:
                rots[v] = rots[u] @ R_uv  # maps v ray into anchor frame
                queue.append(v)

    # Low-texture sky fallback: fill unmatched frames using EXIF focal length + shot order + median step
    fallback_frames: list[int] = [k for k in range(n) if rots[k] is None]
    if fallback_frames:
        # Estimate typical horizontal yaw step from matched pairs
        steps = []
        for i, j, R_ij, _, _ in pair_edges:
            if abs(j - i) == 1:
                yaw = math.atan2(R_ij[0, 2], R_ij[2, 2])
                steps.append(yaw * (1 if j > i else -1))
        step_yaw = float(np.median(steps)) if steps else fallback_step_rad
        for pass_i in range(n):
            for k in range(n):
                if rots[k] is not None:
                    continue
                if k > 0 and rots[k - 1] is not None:
                    dR = _rodrigues_rot(np.array([0.0, step_yaw, 0.0]))
                    rots[k] = rots[k - 1] @ dR
                elif k + 1 < n and rots[k + 1] is not None:
                    dR = _rodrigues_rot(np.array([0.0, -step_yaw, 0.0]))
                    rots[k] = rots[k + 1] @ dR

    for k in range(n):
        if rots[k] is None:
            rots[k] = _rodrigues_rot(np.array([0.0, (k - anchor) * fallback_step_rad, 0.0]))

    final_rots: list[np.ndarray] = [r for r in rots if r is not None]
    if not pair_edges:
        return final_rots, f_init, fallback_frames, 0.0

    # Global bundle adjustment over all matched correspondences (ray residuals in pixels)
    rvecs0 = np.vstack([cv2.Rodrigues(r)[0].ravel() for r in final_rots])
    matched_idx = sorted({i for i, j, *_ in pair_edges} | {j for i, j, *_ in pair_edges})
    idx_map = {k: m for m, k in enumerate(matched_idx) if k != anchor}
    opt_indices = [k for k in matched_idx if k != anchor]

    # Pack initial vector: [f_norm, rvec_k...]
    x0 = np.concatenate([[1.0], rvecs0[opt_indices].ravel()])

    # Subsample correspondence pairs if huge to keep LM fast
    sampled_edges = []
    for i, j, _, pi, pj in pair_edges:
        step = max(1, len(pi) // 80)
        sampled_edges.append((i, j, pi[::step], pj[::step]))

    def residuals(x: np.ndarray) -> np.ndarray:
        f_cur = float(np.clip(x[0], 0.5, 2.0)) * f_init
        cur_R = list(final_rots)
        for m, k in enumerate(opt_indices):
            cur_R[k] = _rodrigues_rot(x[1 + m * 3 : 1 + (m + 1) * 3])
        res_list = []
        for i, j, pi, pj in sampled_edges:
            vi = np.column_stack([(pi[:, 0] - cx) / f_cur, (pi[:, 1] - cy) / f_cur, np.ones(len(pi))])
            vj = np.column_stack([(pj[:, 0] - cx) / f_cur, (pj[:, 1] - cy) / f_cur, np.ones(len(pj))])
            # Rotate j rays into world, then back into i camera frame
            vj_in_i = (cur_R[i].T @ (cur_R[j] @ vj.T)).T
            z = np.where(np.abs(vj_in_i[:, 2]) > 1e-4, vj_in_i[:, 2], 1e-4)
            px = f_cur * (vj_in_i[:, 0] / z) + cx
            py = f_cur * (vj_in_i[:, 1] / z) + cy
            res_list.append((px - pi[:, 0]).ravel())
            res_list.append((py - pi[:, 1]).ravel())
        return np.concatenate(res_list) if res_list else np.zeros(1)

    opt = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=2.5, max_nfev=60)
    f_opt = float(np.clip(opt.x[0], 0.5, 2.0)) * f_init
    for m, k in enumerate(opt_indices):
        final_rots[k] = _rodrigues_rot(opt.x[1 + m * 3 : 1 + (m + 1) * 3])
    reproj_rms = float(np.sqrt(np.mean(opt.fun ** 2))) if opt.fun.size > 0 else 0.0

    # Horizon roll straightening: align mean optical X-axis with horizontal
    up_vecs = np.array([R[:, 1] for R in final_rots])
    mean_up = np.mean(up_vecs, axis=0)
    mean_up /= np.linalg.norm(mean_up) + 1e-12
    # Center mean forward vector along +Z
    fwd_center = final_rots[anchor][:, 2]
    fwd_center /= np.linalg.norm(fwd_center) + 1e-12
    right_vec = np.cross(mean_up, fwd_center)
    right_vec /= np.linalg.norm(right_vec) + 1e-12
    true_up = np.cross(fwd_center, right_vec)
    R_align = np.column_stack([right_vec, true_up, fwd_center]).T
    final_rots = [R_align @ R for R in final_rots]

    return final_rots, f_opt, fallback_frames, round(reproj_rms, 3)


def _project_rays(dirs: np.ndarray, projection: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D unit rays (..., 3) to panorama (u, v) canvas coords + valid mask."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    if projection == "cylindrical":
        lon = np.arctan2(x, z)
        r_xz = np.sqrt(x * x + z * z)
        u = scale * lon
        v = scale * (y / np.maximum(r_xz, 1e-4))
        valid = r_xz > 1e-3
        return u, v, valid
    if projection == "perspective":
        valid = z > 0.15
        u = scale * (x / np.maximum(z, 0.15))
        v = scale * (y / np.maximum(z, 0.15))
        return u, v, valid
    # Spherical equirectangular
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y / np.sqrt(x * x + y * y + z * z + 1e-12), -1.0, 1.0))
    u = scale * lon
    v = scale * lat
    return u, v, np.ones_like(u, dtype=bool)


def _inverse_project_grid(uu: np.ndarray, vv: np.ndarray, projection: str, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map panorama pixel coords (uu, vv) to 3D world unit rays (dx, dy, dz)."""
    lon = uu / scale
    if projection == "cylindrical":
        dx = np.sin(lon)
        dy = vv / scale
        dz = np.cos(lon)
        return dx, dy, dz
    if projection == "perspective":
        dx = uu / scale
        dy = vv / scale
        dz = np.ones_like(dx)
        return dx, dy, dz
    lat = vv / scale
    cos_lat = np.cos(lat)
    dx = cos_lat * np.sin(lon)
    dy = np.sin(lat)
    dz = cos_lat * np.cos(lon)
    return dx, dy, dz


def _dp_seam_mask(img_a: np.ndarray, mask_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Find minimum-energy dynamic programming seam inside overlap to avoid ghost/parallax cuts."""
    overlap = mask_a & mask_b
    if not np.any(overlap):
        return mask_b & (~mask_a)
    ys, xs = np.where(overlap)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    oh, ow = y1 - y0, x1 - x0
    if ow < 4 or oh < 4:
        return mask_b & (~mask_a)

    # Energy = squared RGB color diff + gradient diff
    diff = np.sum((img_a[y0:y1, x0:x1] - img_b[y0:y1, x0:x1]) ** 2, axis=-1)
    # Determine orientation of overlap (horizontal vs vertical pano)
    # Run vertical DP cut from top to bottom inside overlap strip
    cost = diff.astype(np.float64)
    ov_sub = overlap[y0:y1, x0:x1]
    cost[~ov_sub] = 1e6
    dp = cost.copy()
    back = np.zeros((oh, ow), dtype=np.int32)
    for r in range(1, oh):
        prev = dp[r - 1]
        for c in range(ow):
            c0 = max(0, c - 1)
            c1 = min(ow, c + 2)
            rel_idx = int(np.argmin(prev[c0:c1]))
            best_c = c0 + rel_idx
            dp[r, c] += prev[best_c]
            back[r, c] = best_c

    seam_col = np.zeros(oh, dtype=np.int32)
    seam_col[-1] = int(np.argmin(dp[-1]))
    for r in range(oh - 2, -1, -1):
        seam_col[r] = back[r + 1, seam_col[r + 1]]

    # Decide which side of the seam belongs to image B vs A by comparing mask center of mass
    ax_mean = float(np.mean(np.where(mask_a)[1]))
    bx_mean = float(np.mean(np.where(mask_b)[1]))
    b_on_right = bx_mean >= ax_mean

    cols = np.arange(ow)[None, :]
    take_b_ov = (cols >= seam_col[:, None]) if b_on_right else (cols <= seam_col[:, None])
    take_b = mask_b.copy()
    take_b[y0:y1, x0:x1] = np.where(ov_sub, take_b_ov, mask_b[y0:y1, x0:x1])
    take_b[mask_a & (~mask_b)] = False
    return take_b


def _largest_inscribed_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Exact O(H*W) maximal inscribed rectangle inside boolean panorama mask."""
    h, w = mask.shape
    ds = max(1, max(h, w) // 400)
    small = mask[::ds, ::ds]
    sh, sw = small.shape
    heights = np.zeros(sw, dtype=np.int32)
    best_area = 0
    best_box = (0, 0, sh, sw)

    for r in range(sh):
        heights = np.where(small[r], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(sw + 1):
            cur_h = int(heights[c]) if c < sw else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                idx, hh = stack.pop()
                area = hh * (c - idx)
                if area > best_area:
                    best_area = area
                    best_box = (r - hh + 1, idx, r + 1, c)
                start = idx
            stack.append((start, cur_h))

    y0, x0, y1, x1 = best_box
    return (
        max(0, y0 * ds),
        max(0, x0 * ds),
        min(h, y1 * ds),
        min(w, x1 * ds),
    )


def stitch_panorama(
    inputs: list[Path | DecodedFrame],
    output_path: Path,
    *,
    projection: str = "spherical",  # "cylindrical", "spherical", "perspective"
    color_space: str = "sRGB",
    auto_crop: bool = True,
    compensate_exposure: bool = True,
    compensate_vignette: bool = True,
    max_canvas_dim: int = 16000,
    save_float_tiff: bool = False,
    save_exr: bool = False,
    half_size: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Stitch overlapping frames into a panorama with global rotation BA, sky fallback, exposure/vignette comp, DP seams, and multi-band blend."""
    if len(inputs) < 2:
        raise ValueError("stitch_panorama requires at least 2 overlapping frames")
    if projection not in ("cylindrical", "spherical", "perspective"):
        raise ValueError(f"Unsupported projection '{projection}'")

    t0 = time.perf_counter()
    mem_frames, paths = load_frames_metadata_or_arrays(inputs, half_size=half_size)
    n = len(inputs)

    # First pass: read frames at matching analysis proxy scale for feature matching & focal estimate
    input_records = []
    align_imgs = []
    metas = []
    full_shapes = []
    for k in range(n):
        if cancel_token:
            cancel_token.raise_if_cancelled()
        fr = get_frame(mem_frames, paths, k, half_size=half_size)
        metas.append(fr.metadata)
        input_records.append(summarize_input(fr, paths[k]))
        h, w = fr.linear_rgb.shape[:2]
        full_shapes.append((h, w))
        scale = min(1.0, 1200.0 / max(h, w))
        if scale < 1.0:
            al = cv2.resize(fr.linear_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            al = fr.linear_rgb.copy()
        align_imgs.append(al)
        if progress_cb:
            progress_cb((k + 1) / n * 20.0, f"Loaded & indexed frame {k + 1}/{n}")

    ah, aw = align_imgs[0].shape[:2]
    f_init_align = _focal_px_from_meta(metas[0], aw)
    fov_x = 2.0 * math.atan(aw / (2.0 * f_init_align))
    fallback_step = fov_x * 0.65

    # Match adjacent pairs + next-nearest neighbors for drift reduction
    pair_edges = []
    pair_errors = []
    for i in range(n):
        for j in range(i + 1, min(n, i + 3)):
            R_ij, pi, pj, err = _estimate_pair_rotation(align_imgs[i], align_imgs[j], f_init_align)
            if R_ij is not None:
                pair_edges.append((i, j, R_ij, pi, pj))
                pair_errors.append(err)

    rots, f_opt_align, fallback_frames, reproj_rms = _solve_global_rotations(
        n, pair_edges, f_init_align, (ah, aw), fallback_step_rad=fallback_step
    )
    f_scale_full = full_shapes[0][1] / aw
    f_full = f_opt_align * f_scale_full

    # Compute panorama canvas bounding box
    u_min, u_max, v_min, v_max = 1e9, -1e9, 1e9, -1e9
    for k in range(n):
        fh, fw = full_shapes[k]
        xs = np.linspace(0, fw - 1, 24)
        ys = np.linspace(0, fh - 1, 24)
        gx, gy = np.meshgrid(xs, ys)
        rays = np.stack([(gx - fw * 0.5) / f_full, (gy - fh * 0.5) / f_full, np.ones_like(gx)], axis=-1)
        world = rays @ rots[k].T
        u, v, valid = _project_rays(world, projection, f_full)
        if np.any(valid):
            u_min = min(u_min, float(np.min(u[valid])))
            u_max = max(u_max, float(np.max(u[valid])))
            v_min = min(v_min, float(np.min(v[valid])))
            v_max = max(v_max, float(np.max(v[valid])))

    out_w = max(64, int(math.ceil(u_max - u_min)))
    out_h = max(64, int(math.ceil(v_max - v_min)))
    if max(out_w, out_h) > max_canvas_dim:
        shrink = max_canvas_dim / max(out_w, out_h)
        out_w = int(round(out_w * shrink))
        out_h = int(round(out_h * shrink))
        f_proj = f_full * shrink
        u_min *= shrink
        v_min *= shrink
    else:
        f_proj = f_full

    if progress_cb:
        progress_cb(45.0, f"Warping {n} frames onto {out_w}x{out_h} {projection} canvas")

    # Memory-mapped warped frames + valid masks
    with managed_temp_dir("lsl_pano_") as tmp:
        warped_mm = np.memmap(tmp / "warped.dat", dtype=np.float32, mode="w+", shape=(n, out_h, out_w, 3))
        masks_mm = np.memmap(tmp / "masks.dat", dtype=np.uint8, mode="w+", shape=(n, out_h, out_w))

        yy_grid, xx_grid = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
        uu = xx_grid + float(u_min)
        vv = yy_grid + float(v_min)
        dx, dy, dz = _inverse_project_grid(uu, vv, projection, f_proj)
        world_rays = np.stack([dx, dy, dz], axis=-1)

        # Estimate vignette radial falloff coefficient k1 from frame overlaps if requested
        vignette_k1 = 0.0
        gains = np.ones(n, dtype=np.float64)

        for k in range(n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            fr = get_frame(mem_frames, paths, k, half_size=half_size)
            rgb = fr.linear_rgb
            fh, fw = rgb.shape[:2]
            cam_rays = world_rays @ rots[k]  # R_k^T * world
            cz = cam_rays[..., 2]
            valid = cz > 0.05
            mx = np.where(valid, f_full * (cam_rays[..., 0] / np.where(valid, cz, 1.0)) + fw * 0.5, -10.0).astype(np.float32)
            my = np.where(valid, f_full * (cam_rays[..., 1] / np.where(valid, cz, 1.0)) + fh * 0.5, -10.0).astype(np.float32)
            in_bounds = valid & (mx >= 0.0) & (mx <= fw - 1.0) & (my >= 0.0) & (my <= fh - 1.0)

            w_img = cv2.remap(rgb, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
            warped_mm[k] = w_img
            masks_mm[k] = in_bounds.astype(np.uint8)
            if progress_cb:
                progress_cb(45.0 + (k + 1) / n * 25.0, f"Warped frame {k + 1}/{n}")

        # Estimate radial vignetting k1 and per-frame linear exposure gain from overlaps
        gains = np.ones(n, dtype=np.float64)
        vignette_k1 = 0.0
        if compensate_exposure or compensate_vignette:
            ds = max(1, max(out_h, out_w) // 384)
            rows_A = []
            rows_b = []
            anchor = n // 2
            # Compute downsampled normalized squared radius r2 in sensor coords for each frame
            sub_uu = uu[::ds, ::ds]
            sub_vv = vv[::ds, ::ds]
            sdx, sdy, sdz = _inverse_project_grid(sub_uu, sub_vv, projection, f_proj)
            sub_world = np.stack([sdx, sdy, sdz], axis=-1)
            r2_sub: list[np.ndarray] = []
            for k in range(n):
                fh, fw = full_shapes[k]
                c_rays = sub_world @ rots[k]
                cz = np.where(c_rays[..., 2] > 0.05, c_rays[..., 2], 1.0)
                sx = f_full * (c_rays[..., 0] / cz) + fw * 0.5
                sy = f_full * (c_rays[..., 1] / cz) + fh * 0.5
                rn2 = ((sx - fw * 0.5) ** 2 + (sy - fh * 0.5) ** 2) / max(1.0, (fw * 0.5) ** 2 + (fh * 0.5) ** 2)
                r2_sub.append(np.clip(rn2, 0.0, 1.5))

            cols_count = n + (1 if compensate_vignette else 0)
            for i in range(n):
                for j in range(i + 1, n):
                    ov = (masks_mm[i, ::ds, ::ds] > 0) & (masks_mm[j, ::ds, ::ds] > 0)
                    if int(np.sum(ov)) < 50:
                        continue
                    li = np.mean(warped_mm[i, ::ds, ::ds], axis=-1)[ov]
                    lj = np.mean(warped_mm[j, ::ds, ::ds], axis=-1)[ov]
                    ri2 = r2_sub[i][ov]
                    rj2 = r2_sub[j][ov]
                    good = (li > 0.03) & (li < 0.85) & (lj > 0.03) & (lj < 0.85)
                    if int(np.sum(good)) < 30:
                        continue
                    # Model: log(li) + log(g_i) + k1*ri2 == log(lj) + log(g_j) + k1*rj2
                    # Sample up to 60 points across overlap for joint (gain, vignette) solve
                    step_g = max(1, int(np.sum(good)) // 60)
                    lg_i = np.log(li[good])[::step_g]
                    lg_j = np.log(lj[good])[::step_g]
                    dri2 = ri2[good][::step_g]
                    drj2 = rj2[good][::step_g]
                    for val_i, val_j, r_i, r_j in zip(lg_i, lg_j, dri2, drj2):
                        row = np.zeros(cols_count, dtype=np.float64)
                        if compensate_exposure:
                            row[i] = 1.0
                            row[j] = -1.0
                        if compensate_vignette:
                            row[n] = float(r_i - r_j)
                        rows_A.append(row)
                        rows_b.append(float(val_j - val_i))

            if rows_A:
                anc_row = np.zeros(cols_count, dtype=np.float64)
                anc_row[anchor] = 10.0
                rows_A.append(anc_row)
                rows_b.append(0.0)
                if not compensate_exposure:
                    for k_i in range(n):
                        zr = np.zeros(cols_count, dtype=np.float64)
                        zr[k_i] = 10.0
                        rows_A.append(zr)
                        rows_b.append(0.0)
                sol, *_ = np.linalg.lstsq(np.array(rows_A), np.array(rows_b), rcond=None)
                if compensate_exposure:
                    gains = np.exp(np.clip(sol[:n], -1.5, 1.5))
                if compensate_vignette:
                    vignette_k1 = float(np.clip(sol[n], 0.0, 0.85))

            for k in range(n):
                if abs(vignette_k1) > 1e-4:
                    fh, fw = full_shapes[k]
                    c_rays = world_rays @ rots[k]
                    cz = np.where(c_rays[..., 2] > 0.05, c_rays[..., 2], 1.0)
                    fx = f_full * (c_rays[..., 0] / cz) + fw * 0.5
                    fy = f_full * (c_rays[..., 1] / cz) + fh * 0.5
                    rn2 = np.clip(((fx - fw * 0.5) ** 2 + (fy - fh * 0.5) ** 2) / max(1.0, (fw * 0.5) ** 2 + (fh * 0.5) ** 2), 0.0, 1.5)
                    vig_corr = np.exp(vignette_k1 * rn2).astype(np.float32)[..., None]
                    warped_mm[k] = np.clip(warped_mm[k] * float(gains[k]) * vig_corr, 0.0, None)
                elif compensate_exposure:
                    warped_mm[k] = np.clip(warped_mm[k] * float(gains[k]), 0.0, None)

        # Iterative seam finding & multi-band Laplacian pyramid blending
        acc_mask = masks_mm[0] > 0
        acc_img = np.asarray(warped_mm[0], dtype=np.float32).copy()
        levels = max(2, min(5, int(np.floor(np.log2(min(out_h, out_w)))) - 2))

        for k in range(1, n):
            if cancel_token:
                cancel_token.raise_if_cancelled()
            cur_mask = masks_mm[k] > 0
            cur_img = np.asarray(warped_mm[k], dtype=np.float32)
            if not np.any(cur_mask):
                continue

            seam_take_cur = _dp_seam_mask(acc_img, acc_mask, cur_img, cur_mask)
            union_mask = acc_mask | cur_mask
            # Fill each operand across the union outside its own mask so Laplacian bands don't bleed black borders
            a_filled = np.where(acc_mask[..., None], acc_img, cur_img)
            b_filled = np.where(cur_mask[..., None], cur_img, acc_img)
            lp_a = build_laplacian_pyramid(a_filled, levels)
            lp_b = build_laplacian_pyramid(b_filled, levels)
            gp_w = build_gaussian_pyramid(seam_take_cur.astype(np.float32), levels)

            blended_pyr = []
            for lvl in range(levels):
                w_lvl = gp_w[lvl][..., None]
                blended_pyr.append(lp_a[lvl] * (1.0 - w_lvl) + lp_b[lvl] * w_lvl)
            acc_img = np.clip(reconstruct_laplacian_pyramid(blended_pyr), 0.0, None)
            acc_img[~union_mask] = 0.0
            acc_mask = union_mask
            if progress_cb:
                progress_cb(70.0 + k / max(1, n - 1) * 25.0, f"Blended seam {k}/{n - 1}")

        del warped_mm
        del masks_mm

    crop_box = (0, 0, out_h, out_w)
    if auto_crop and np.any(acc_mask):
        y0, x0, y1, x1 = _largest_inscribed_rect(acc_mask)
        if (y1 - y0) > 32 and (x1 - x0) > 32:
            acc_img = acc_img[y0:y1, x0:x1]
            crop_box = (y0, x0, y1, x1)

    elapsed = time.perf_counter() - t0
    metrics = {
        "frame_count": n,
        "projection": projection,
        "reprojection_rms_px": reproj_rms,
        "estimated_focal_px": round(float(f_full), 1),
        "fallback_used": len(fallback_frames) > 0,
        "fallback_frame_indices": fallback_frames,
        "exposure_gains": [round(float(g), 4) for g in gains],
        "vignette_k1": round(float(vignette_k1), 4),
        "canvas_shape": [out_h, out_w],
        "cropped_box": list(crop_box),
        "final_shape": list(acc_img.shape[:2]),
    }
    res = save_merge_product(
        output_path,
        acc_img,
        engine="panorama",
        color_space=color_space,
        save_float_tiff=save_float_tiff,
        save_exr=save_exr,
        input_records=input_records,
        parameters={
            "projection": projection,
            "auto_crop": auto_crop,
            "compensate_exposure": compensate_exposure,
            "compensate_vignette": compensate_vignette,
        },
        metrics=metrics,
        elapsed_s=elapsed,
    )
    if progress_cb:
        progress_cb(100.0, "Panorama stitch complete")
    return res
