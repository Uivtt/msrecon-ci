"""像素级校准：不再依赖阈值化连通域取 bbox，而是穷举搜索使
「滑块贴回后与标准图完全一致」的精确 (X, Y)。

原理：
    bg  = 标准图把一个矩形区域用 inpaint 填平
    pz  = 该区域的原始像素（带 alpha）
    因此存在唯一 (X,Y) 使得  paste(bg, pz, X, Y) == std

搜索策略：
    1. 先用阈值化差异找粗定位 (cx, cy) 和滑块尺寸 (mw, mh)
    2. 在 ±R 范围内逐像素穷举 (X, Y)
    3. 目标函数：mask 区域内 paste 结果与 std 的平方误差和 (SSE)
    4. 取 SSE 最小者，并报告该点的平均绝对误差

输出 meta_pixel.jsonl：{id, x, y, sse, mae, exact}
    exact=True 表示 mae < 0.5（真正逐像素一致）

用法：
    python calibrate.py                  # 处理 raw/{bg,pz,stb}
    python calibrate.py inbox2 dataset3  # 处理指定 inbox -> 输出目录
"""
import cv2
import numpy as np
import json
import sys
from pathlib import Path

RADIUS = 12          # 搜索半径
EXACT_MAE = 0.05     # 判定"逐像素一致"的阈值（alpha 混合下应 < 0.01）


def get_mask(pz):
    a = pz[:, :, 3] if pz.ndim == 3 and pz.shape[2] == 4 else \
        cv2.cvtColor(pz, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(a > 10)
    if len(xs) < 20:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    m = a[y0:y1 + 1, x0:x1 + 1] > 128
    if m.sum() < 20:
        return None
    return m, x0, y0


def sse_at(bg, std, pz, m, px0, py0, X, Y):
    """把 pz 以 alpha 混合方式贴到 (X,Y) 后，与 std 的 SSE 和 MAE。

    前端渲染是 alpha 混合（不透明处 alpha=255，边缘抗锯齿），
    用硬阈值贴图会在边缘留下 1-4 个灰度级的系统误差。
    """
    mh, mw = m.shape
    H, W = bg.shape[:2]
    if X < 0 or Y < 0 or Y + mh > H or X + mw > W:
        return None
    sub = pz[py0:py0 + mh, px0:px0 + mw]
    a = (sub[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    rgb = sub[:, :, :3].astype(np.float32)
    roi = bg[Y:Y + mh, X:X + mw].astype(np.float32)
    ref = std[Y:Y + mh, X:X + mw].astype(np.float32)
    pasted = roi * (1.0 - a) + rgb * a
    diff = pasted - ref
    # 只在 alpha > 0 的区域计分
    wgt = (sub[:, :, 3] > 0)
    if not wgt.any():
        return None
    d = diff[wgt]
    sse = float((d.astype(np.float64) ** 2).sum())
    mae = float(np.abs(d).mean())
    return sse, mae


def coarse(bg, std, pz):
    """阈值化找粗定位"""
    d = cv2.cvtColor(cv2.absdiff(std, bg), cv2.COLOR_BGR2GRAY)
    m = (d > 20).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = max(range(1, n), key=lambda k: stats[k][4])
    x, y, w, h, area = stats[i]
    if area < 40:
        return None
    return int(x), int(y)


def calibrate(bg, std, pz, radius=RADIUS):
    g = get_mask(pz)
    if g is None:
        return None
    m, px0, py0 = g
    c = coarse(bg, std, pz)
    if c is None:
        return None
    cx, cy = c

    best = (float("inf"), 0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            X, Y = cx + dx, cy + dy
            r = sse_at(bg, std, pz, m, px0, py0, X, Y)
            if r is None:
                continue
            sse, mae = r
            if sse < best[0]:
                best = (sse, X, Y)

    if best[0] == float("inf"):
        return None
    _, X, Y = best
    sse, mae = sse_at(bg, std, pz, m, px0, py0, X, Y)
    return {"x": X, "y": Y, "w": m.shape[1], "h": m.shape[0],
            "sse": round(sse, 1), "mae": round(mae, 4),
            "exact": mae < EXACT_MAE}


def load_triplets(root):
    """从 raw/ 或 inbox/ 读取三元组"""
    root = Path(root)
    out = []
    if (root / "bg").is_dir() and (root / "stb").is_dir():
        for p in sorted((root / "stb").glob("*.png")):
            h = p.stem
            bgp = root / "bg" / f"{h}.png"
            pzp = root / "pz" / f"{h}.png"
            if bgp.exists() and pzp.exists():
                out.append((h, bgp, pzp, p))
    else:
        for p in sorted(root.glob("*_std.png")):
            h = p.stem[:-4]
            bgp = root / f"{h}_bg.png"
            pzp = root / f"{h}_pz.png"
            if bgp.exists() and pzp.exists():
                out.append((h, bgp, pzp, p))
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "raw"
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "calib")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "images").mkdir(exist_ok=True)

    trips = load_triplets(src)
    print(f"载入 {len(trips)} 组\n")
    print(f"{'id':14} {'X':>4} {'Y':>4} {'尺寸':>9} {'MAE':>8} {'SSE':>10} 状态")
    print("-" * 62)

    meta = (dst / "meta_pixel.jsonl").open("w")
    ok = exact_n = 0
    for h, bgp, pzp, stp in trips:
        bg = cv2.imread(str(bgp))
        pz = cv2.imread(str(pzp), cv2.IMREAD_UNCHANGED)
        std = cv2.imread(str(stp))
        if bg is None or pz is None or std is None:
            print(f"{h:14} 读取失败")
            continue
        if std.shape[:2] != bg.shape[:2]:
            std = cv2.resize(std, (bg.shape[1], bg.shape[0]),
                             interpolation=cv2.INTER_AREA)
        r = calibrate(bg, std, pz)
        if r is None:
            print(f"{h:14} {'-':>4} {'-':>4} {'-':>9} {'-':>8} {'-':>10} 无缺口")
            continue
        state = "精确" if r["exact"] else ("接近" if r["mae"] < 2 else "偏差大")
        print(f"{h:14} {r['x']:>4} {r['y']:>4} "
              f"{str(r['w'])+'x'+str(r['h']):>9} {r['mae']:>8.4f} {r['sse']:>10.1f} {state}")
        r["id"] = h
        meta.write(json.dumps(r) + "\n")
        ok += 1
        if r["exact"]:
            exact_n += 1
        cv2.imwrite(str(dst / "images" / f"{h}_bg.png"), bg)
        cv2.imwrite(str(dst / "images" / f"{h}_pz.png"), pz)

    meta.close()
    print("-" * 62)
    print(f"有效 {ok}/{len(trips)}  逐像素精确 {exact_n}/{ok}")


if __name__ == "__main__":
    main()