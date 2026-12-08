"""整理员：合并同一 lane 的多个采集分支，按 md5 去重。"""
import os, sys, json, shutil
from pathlib import Path

def main():
    srcs=[Path(p) for p in os.environ.get("SRC","").split(",") if p.strip()]
    out=Path(os.environ.get("OUT","raw"))
    (out/"bg").mkdir(parents=True, exist_ok=True)
    (out/"pz").mkdir(parents=True, exist_ok=True)
    seen={}
    for s in srcs:
        md=s/"meta.jsonl"
        if not md.exists():
            print(f"  跳过 {s}（无 meta）"); continue
        for line in md.read_text().splitlines():
            if not line.strip(): continue
            try: r=json.loads(line)
            except Exception: continue
            h=r.get("h")
            if not h or h in seen: continue
            b=s/"bg"/f"{h}.png"; z=s/"pz"/f"{h}.png"
            if not b.exists() or not z.exists(): continue
            shutil.copy(b, out/"bg"/f"{h}.png")
            shutil.copy(z, out/"pz"/f"{h}.png")
            seen[h]=r
    with open(out/"meta.jsonl","w") as f:
        for r in seen.values(): f.write(json.dumps(r)+"\n")
    print(f"合并 {len(seen)} 对 -> {out}")

if __name__=="__main__":
    main()
