"""把采集来的三元组（bg / pz / std）转成带 ground truth 的训练集。

输入目录结构（每张样本三个同名文件，扩展名可混）：
    inbox/
      0001_bg.png     300x300  验证码背景（inpainted，缺口已被抹平）
      0001_pz.png     任意尺寸 RGBA 滑块素材
      0001_std.png    300x300  标准图（完整原图，缺口未被抹除）

输出：
    dataset/
      meta.jsonl       每行 {id, x, y, w, h, overlap, ok}
      images/{id}_bg.png
      images/{id}_pz.png
      rejected.txt     未通过校验的样本及原因

校验规则（不达标直接拒收，避免把脏数据喂进训练）：
  1. std 与 bg 必须同尺寸；不等则按 bg 尺寸做 INTER_AREA 缩放
  2. 做差后最大连通域面积 >= 100px
  3. 该区域与滑块 alpha mask 的重合度 >= 90%
  4. 一致性复核：把滑块贴回 (x,y) 后与 std 的平均差 <= 2.0
"""
import cv2
import numpy as np
import json
import sys
from pathlib import Path

IN = Path(sys.argv[1] if len(sys.argv) > 1 else "inbox")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "dataset")
MIN_AREA = 100
MIN_OVERLAP = 0.90
MAX_RECON_ERR = 2.0


def load_any(stem, suffix):
    for ext in (".png", ".PNG", ".jpg", ".jpeg", ".webp"):
        p = IN / f"{stem}{suffix}{ext}"
        if p.exists():
            return cv2.imread(str(p), cv2.IMREAD_UNCHANGED if suffix == "_pz" else cv2.IMREAD_COLOR)
    return None


def alpha_mask(pz):
    if pz.ndim == 3 and pz.shape[2] == 4:
        a = pz[:, :, 3]
    else:
        g = cv2.cvtColor(pz, cv2.COLOR_BGR2GRAY)
        a = np.where(g > 250, 0, 255).astype(np.uint8)
    ys, xs = np.where(a > 10)
    if len(xs) < 30:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return a, x0, x1, y0, y1


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    meta = (OUT / "meta.jsonl").open("w")
    rejects = []

    stems = sorted({p.stem.rsplit("_", 1)[0] for p in IN.glob("*_bg.*")})
    print(f"发现 {len(stems)} 组样本")

    ok_n = 0
    for i, stem in enumerate(stems, 1):
        bg = load_any(stem, "_bg")
        pz = load_any(stem, "_pz")
        std = load_any(stem, "_std")
        if bg is None or pz is None or std is None:
            rejects.append(f"{stem}: 缺文件 bg={bg is not None} pz={pz is not None} std={std is not None}")
            continue

        if std.shape[:2] != bg.shape[:2]:
            std = cv2.resize(std, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)

        am = alpha_mask(pz)
        if am is None:
            rejects.append(f"{stem}: 滑块 alpha 过小")
            continue
        a, px0, px1, py0, py1 = am
        mw, mh = px1 - px0 + 1, py1 - py0 + 1
        mask = a[py0:py1 + 1, px0:px1 + 1] > 128

        # 1) 做差定位
        d = cv2.cvtColor(cv2.absdiff(std, bg), cv2.COLOR_BGR2GRAY)
        m = (d > 20).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            rejects.append(f"{stem}: 差分无连通域")
            continue
        idx = max(range(1, n), key=lambda k: stats[k][4])
        x, y, w, h, area = stats[idx]
        if area < MIN_AREA:
            rejects.append(f"{stem}: 差异区面积 {area} < {MIN_AREA}")
            continue

        # 2) 与滑块 mask 重合度
        win = d[y:y + mh, x:x + mw]
        if win.shape != mask.shape:
            pad = np.zeros(mask.shape, np.float32)
            hh = min(mask.shape[0], win.shape[0])
            ww = min(mask.shape[1], win.shape[1])
            pad[:hh, :ww] = win[:hh, :ww]
            win = pad
        ov = float(((win > 10) & mask).sum()) / max(int(mask.sum()), 1)

        # 3) 一致性复核：把滑块贴回 (x,y) 后与 std 比对
        #    滑块像素 pz[py0+yy, px0+xx] 对应 bg[y+yy, x+xx]
        recon = bg.copy()
        for yy in range(mh):
            for xx in range(mw):
                if mask[yy, xx]:
                    ty, tx = y + yy, x + xx
                    if 0 <= ty < bg.shape[0] and 0 <= tx < bg.shape[1]:
                        recon[ty, tx] = pz[py0 + yy, px0 + xx, :3]
        err = float(cv2.absdiff(recon, std).mean())

        passed = ov >= MIN_OVERLAP and err <= MAX_RECON_ERR
        if not passed:
            rejects.append(f"{stem}: overlap={ov:.3f} recon_err={err:.2f}")

        cv2.imwrite(str(OUT / f"images/{stem}_bg.png"), bg)
        cv2.imwrite(str(OUT / f"images/{stem}_pz.png"), pz)
        meta.write(json.dumps({
            "id": stem, "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "px_off": [px0, py0], "overlap": round(ov, 4),
            "recon_err": round(err, 3), "ok": passed}, ensure_ascii=False) + "\n")
        if passed:
            ok_n += 1
        if i % 50 == 0:
            print(f"  {i}/{len(stems)}  通过 {ok_n}", flush=True)

    meta.close()
    (OUT / "rejected.txt").write_text("\n".join(rejects), encoding="utf-8")
    print(f"\n完成：{len(stems)} 组，通过 {ok_n} 组，拒收 {len(rejects)} 组")
    print(f"  meta: {OUT/'meta.jsonl'}")
    print(f"  拒收原因: {OUT/'rejected.txt'}")


if __name__ == "__main__":
    main()