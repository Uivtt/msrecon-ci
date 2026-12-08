"""校准师：对重组后的每组做像素级校准与质量门限，产出训练集。"""
import os, sys, json, glob, shutil
from pathlib import Path

MIN_MAE=float(os.environ.get("MIN_MAE","3.0"))
MIN_AREA=int(os.environ.get("MIN_AREA","40"))
MIN_TRUTH_RATE=float(os.environ.get("MIN_TRUTH_RATE","0.5"))

def main():
    src=Path(os.environ.get("SRC","groups"))
    out=Path(os.environ.get("OUT","dataset"))
    (out/"items").mkdir(parents=True, exist_ok=True)

    rows=[]; rejected=[]
    for d in sorted(glob.glob(str(src/"*/"))):
        d=Path(d)
        tf=d/"truth.jsonl"
        if not tf.exists(): continue
        rs=[]
        for line in tf.read_text().splitlines():
            if not line.strip(): continue
            try: r=json.loads(line)
            except Exception: continue
            if "x" not in r: continue
            if r.get("mae",99)>MIN_MAE: continue
            if r.get("area",0)<MIN_AREA: continue
            r["group"]=d.name
            rs.append(r)
        total=sum(1 for line in tf.read_text().splitlines() if line.strip())
        rate=len(rs)/max(total,1)
        if rate<MIN_TRUTH_RATE:
            rejected.append({"group":d.name,"rate":round(rate,3),"n":total})
            continue
        rows.extend(rs)
    with open(out/"items.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    json.dump({"accepted":len(rows),"rejected_groups":rejected},
              open(out/"calib_report.json","w"), ensure_ascii=False, indent=2)
    print(f"校准通过 {len(rows)} 条，剔除 {len(rejected)} 组")
    for x in rejected: print(f"  剔除 {x['group']}: 真值率 {x['rate']}")

if __name__=="__main__":
    main()
