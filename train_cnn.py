"""在 GitHub Actions（CPU）上训练 x 坐标定位模型。

任务化简依据（由 12 组真值验证）：
    滑块的 y 偏移 == 目标 y，因此 y 无需预测，问题是一维的 300 类分类。

输入：bg (3,300,300) + pz 通道 (1,300,300，贴在它与 bg 对齐的 y 位置)
输出：300 维 logits，softmax 后为「缺口位于 x」的概率
损失：交叉熵，真值 x 为标签

用法：
    python train_cnn.py --data dataset3 --epochs 120 --out runs
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

W = H = 300
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_meta(root):
    rows = []
    for line in (Path(root) / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok"):
            rows.append(r)
    return rows


def pz_channel(pz, y_target):
    """把滑块渲染成一张单通道图，贴在它与目标对齐的 y 行上。"""
    ch = np.zeros((H, W), np.float32)
    a = pz[:, :, 3].astype(np.float32) / 255.0
    ys, xs = np.where(a > 0.02)
    if len(xs) == 0:
        return ch
    py0, py1 = ys.min(), ys.max()
    px0 = xs.min()
    mh = py1 - py0 + 1
    if y_target + mh > H:
        mh = H - y_target
    ch[y_target:y_target + mh, :] = 0.0
    # 先把滑块整条（含透明边缘）放到一个临时宽度为 300 的条带上，
    # x 位置未知故从 0 开始，靠卷积自己去找平移不变性
    strip = np.zeros((mh, W), np.float32)
    mw = min(pz.shape[1], W)
    strip[:, :mw] = a[py0:py0 + mh, :mw]
    ch[y_target:y_target + mh, :] = strip
    return ch


class GapDataset(Dataset):
    def __init__(self, root, rows, train=True):
        self.root = Path(root)
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def _aug(self, bg):
        """只做不改变几何位置的增强"""
        if random.random() < 0.5:
            bg = cv2.convertScaleAbs(
                bg, alpha=random.uniform(0.9, 1.1), beta=random.randint(-12, 12))
        if random.random() < 0.3:
            n = np.random.normal(0, random.uniform(1, 4), bg.shape)
            bg = np.clip(bg.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return bg

    def __getitem__(self, i):
        r = self.rows[i]
        iid = r["id"]
        bg = cv2.imread(str(self.root / "images" / f"{iid}_bg.png"))
        pz = cv2.imread(str(self.root / "images" / f"{iid}_pz.png"),
                        cv2.IMREAD_UNCHANGED)
        bg = cv2.resize(bg, (W, H))
        if self.train:
            bg = self._aug(bg)

        x_img = torch.from_numpy(bg[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        x_img = (x_img - MEAN) / STD

        y_off = int(r.get("px_off", [0, r["y"]])[1])
        ch = pz_channel(pz, y_off)
        x_ch = torch.from_numpy(ch).unsqueeze(0)

        x = torch.cat([x_img, x_ch], dim=0)          # 4 通道
        label = torch.tensor(int(r["x"]), dtype=torch.long)
        return x, label, iid


class Net(nn.Module):
    def __init__(self, in_ch=4, width=32):
        super().__init__()
        def blk(i, o, s=2):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, s, 1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            blk(in_ch, width, 2),        # 150
            blk(width, width, 1),
            blk(width, width * 2, 2),    # 75
            blk(width * 2, width * 2, 1),
            blk(width * 2, width * 4, 2),  # 38
            blk(width * 4, width * 4, 1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),   # -> (C,1,38)
            nn.Conv2d(width * 4, 128, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, W, 1),              # -> (300,1,38)
        )

    def forward(self, x):
        f = self.head(self.body(x))            # (B,300,1,38)
        f = f.mean(dim=3).squeeze(2)           # (B,300)
        return f


def predict_x(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, iid in loader:
            logits = model(x.to(device))
            pred = logits.argmax(1).cpu().numpy()
            out.extend(zip(iid, pred.tolist()))
    return dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset3")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    rows = load_meta(args.data)
    print(f"样本 {len(rows)} 组")
    if len(rows) < 4:
        print("样本太少，至少需要 4 组")
        return
    Path(args.out).mkdir(parents=True, exist_ok=True)

    # 留一交叉验证：每组轮流当验证集
    results = []
    for hold in range(len(rows)):
        tr = [r for i, r in enumerate(rows) if i != hold]
        va = [rows[hold]]
        ds_tr = GapDataset(args.data, tr, train=True)
        ds_va = GapDataset(args.data, va, train=False)
        dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=0)
        dl_va = DataLoader(ds_va, batch_size=1, shuffle=False, num_workers=0)

        model = Net().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        for ep in range(args.epochs):
            model.train()
            tot = 0.0
            for x, y, _ in dl_tr:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                opt.step()
                tot += loss.item() * x.size(0)
            sched.step()
            if (ep + 1) % 30 == 0:
                print(f"  hold={hold} ep={ep+1} loss={tot/len(ds_tr):.3f}", flush=True)

        pred = predict_x(model, dl_va, device)
        iid = va[0]["id"]
        tx = int(va[0]["x"])
        px = pred[iid]
        ok = abs(px - tx) <= 3
        results.append({"id": iid, "pred": px, "true": tx,
                        "err": abs(px - tx), "ok": ok})
        print(f"  {iid}: 预测 {px}  真值 {tx}  {'✓' if ok else '✗'}", flush=True)

    hit = sum(1 for r in results if r["ok"])
    print(f"\n留一验证: {hit}/{len(results)} = {hit/len(results)*100:.1f}%")
    print(f"平均误差: {np.mean([r['err'] for r in results]):.1f}px")
    (Path(args.out) / "cv_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))

    # 全量训练并保存
    ds_all = GapDataset(args.data, rows, train=True)
    dl_all = DataLoader(ds_all, batch_size=args.bs, shuffle=True, num_workers=0)
    model = Net().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(args.epochs):
        model.train()
        for x, y, _ in dl_all:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
    torch.save(model.state_dict(), Path(args.out) / "model.pt")
    print(f"模型已保存: {Path(args.out)/'model.pt'}")


if __name__ == "__main__":
    main()