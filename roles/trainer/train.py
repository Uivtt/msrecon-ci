"""训练师：把校准后的训练集转格式、推 CI、触发训练。"""
import os, sys, json, shutil, subprocess
from pathlib import Path

def main():
    src=Path(os.environ.get("SRC","dataset"))
    repo=Path(os.environ.get("REPO", str(Path.home()/"workspace"/"msrecon-ci")))
    ver=int(os.environ.get("VERSION","1"))

    items=src/"items.jsonl"
    if not items.exists(): sys.exit("缺 items.jsonl")
    rows=[json.loads(l) for l in items.read_text().splitlines() if l.strip()]

    ts=src/"trainset"; (ts/"images").mkdir(parents=True, exist_ok=True)
    if (ts/"images").exists(): shutil.rmtree(ts/"images")
    (ts/"images").mkdir(parents=True)
    meta=[]
    for r in rows:
        h=Path(r["id"]).name
        g=r.get("group","")
        cands=[(Path("groups")/g/"bg"/h, Path("groups")/g/"pz"/h),
               (Path("raw/bg")/h, Path("raw/pz")/h)]
        bg=pz=None
        for b,p in cands:
            if b.exists() and p.exists(): bg,pz=b,p; break
        if bg is None: continue
        stem=f"{g}_{Path(h).stem}"
        shutil.copy(bg, ts/"images"/f"{stem}_bg.png")
        shutil.copy(pz, ts/"images"/f"{stem}_pz.png")
        meta.append({"id":stem,"x":r["x"],"y":r["y"],"w":r["w"],"h":r["h"],
                     "mae":r.get("mae",0),"ok":True,"group":g})
    with open(ts/"meta.jsonl","w") as f:
        for m in meta: f.write(json.dumps(m,ensure_ascii=False)+"\n")
    print(f"训练集 {len(meta)} 组")

    dst=repo/"dataset4"
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(ts, dst)
    for cmd in [["git","-C",str(repo),"add","-A"],
                ["git","-C",str(repo),"-c","user.name=Uivtt",
                 "-c","user.email=Uivtt@users.noreply.github.com",
                 "commit","-m",f"role: trainer v{ver} ({len(meta)} groups)"],
                ["git","-C",str(repo),"push","-q","origin","main"]]:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
        if r.returncode!=0 and "nothing to commit" not in (r.stdout+r.stderr):
            print(f"  {cmd[3]} 失败: {(r.stderr or r.stdout)[:100]}")
    print("已推送仓库")

if __name__=="__main__":
    main()
