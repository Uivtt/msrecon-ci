"""重组整理员：合并多条 lane 的分组，按成员集合去重。

判定同组：成员交集 / 较小集合 >= 0.5
"""
import os, sys, json, pickle, glob
from pathlib import Path

def load_group(d):
    tf=Path(d)/"truth.jsonl"
    if not tf.exists(): return None
    ids=set()
    for line in tf.read_text().splitlines():
        if not line.strip(): continue
        try: ids.add(Path(json.loads(line)["id"]).stem)
        except Exception: pass
    return ids or None

def main():
    srcs=[Path(p) for p in os.environ.get("SRC","").split(",") if p.strip()]
    out=Path(os.environ.get("OUT","groups"))
    out.mkdir(parents=True, exist_ok=True)

    all_groups=[]
    for s in srcs:
        for d in sorted(glob.glob(str(s/"*/"))):
            ids=load_group(d)
            if ids: all_groups.append((Path(d), ids))
    print(f"输入 {len(all_groups)} 组")

    # 贪心合并：成员重合度 >=0.5 视为同组
    merged=[]
    for d,ids in all_groups:
        placed=False
        for item in merged:
            inter=len(ids & item["ids"])
            if inter / max(min(len(ids),len(item["ids"])),1) >= 0.5:
                item["srcs"].append(d); item["ids"] |= ids; placed=True; break
        if not placed:
            merged.append({"srcs":[d], "ids":set(ids)})
    print(f"合并后 {len(merged)} 组")

    # 输出：每组复制 std + truth，bg/pz 用符号链接指回原组
    idx=[]
    for i,item in enumerate(sorted(merged, key=lambda x:-len(x["ids"]))):
        name=f"m{i+1:03d}_{len(item['ids'])}"
        d=out/name
        (d/"std").mkdir(parents=True, exist_ok=True)
        src0=item["srcs"][0]
        # 取成员最多的源组的 std 和 truth
        best=max(item["srcs"], key=lambda p:len(load_group(p) or set()))
        if (best/"std"/"_recon.png").exists():
            import shutil; shutil.copy(best/"std"/"_recon.png", d/"std"/"_recon.png")
        # truth 合并去重
        seen=set(); rows=[]
        for s in item["srcs"]:
            tf=s/"truth.jsonl"
            if not tf.exists(): continue
            for line in tf.read_text().splitlines():
                if not line.strip(): continue
                try: r=json.loads(line)
                except Exception: continue
                k=(Path(r["id"]).stem, r.get("x"), r.get("y"))
                if k in seen: continue
                seen.add(k); rows.append(r)
        with open(d/"truth.jsonl","w") as f:
            for r in rows: f.write(json.dumps(r)+"\n")
        meta={"size":len(item["ids"]), "srcs":[str(s) for s in item["srcs"]],
              "truth_ok":sum(1 for r in rows if "x" in r), "truth_total":len(rows)}
        json.dump(meta, open(d/"meta.json","w"), ensure_ascii=False)
        idx.append({"group":name, **meta})
        print(f"  {name}: {len(item['ids'])}张 来自{len(item['srcs'])}组")
    json.dump(idx, open(out/"index.json","w"), ensure_ascii=False, indent=2)

if __name__=="__main__":
    main()
