"""CI 分片聚类 v2：双向互检 + 内点空间分布 + 严格阈值。"""
import cv2, glob, sys, os, pickle, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MIN_GOOD=25       # 单向 good match 下限
MIN_MUTUAL=20     # 双向互检后下限
MIN_INLIER=30     # RANSAC 内点下限
MIN_CELLS=4       # 内点需覆盖 3x3 网格中的格数
SCALE_TOL=0.02    # 缩放容差 ±2%

def extract(p, nf=400):
    g=cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if g is None: return None
    k,d=cv2.SIFT_create(nfeatures=nf).detectAndCompute(g,None)
    if d is None or len(k)<25: return None
    return (p, np.float32([x.pt for x in k]), d)

def main():
    bgdir=sys.argv[1]; outdir=sys.argv[2]
    shard=int(sys.argv[sys.argv.index("--shard")+1])
    total=int(sys.argv[sys.argv.index("--total")+1])
    os.makedirs(outdir, exist_ok=True)

    files=sorted(glob.glob(os.path.join(bgdir,"*.png")))
    n=len(files)
    print(f"共 {n} 张，分片 {shard}/{total}", flush=True)

    t0=time.time()
    items=[None]*n
    with ThreadPoolExecutor(4) as ex:
        for i,r in enumerate(ex.map(extract, files)): items[i]=r
    valid=[x for x in items if x]
    print(f"SIFT 完成 {len(valid)} 张 {time.time()-t0:.0f}s", flush=True)

    i_start = shard * len(valid) // total
    i_end   = (shard+1) * len(valid) // total
    print(f"负责 i ∈ [{i_start},{i_end})", flush=True)

    bf=cv2.BFMatcher()
    def verify(pair):
        i,j=pair
        a,ka,da=valid[i]; b,kb,db=valid[j]
        try:
            m_ab=bf.knnMatch(da,db,k=2)
            m_ba=bf.knnMatch(db,da,k=2)
        except Exception: return None
        good=[x for x,y in m_ab if x.distance<0.75*y.distance]
        if len(good)<MIN_GOOD: return None
        rev={}
        for x,y in m_ba:
            if x.distance<0.75*y.distance: rev[x.queryIdx]=y.trainIdx
        mutual=[g for g in good if rev.get(g.trainIdx)==g.queryIdx]
        if len(mutual)<MIN_MUTUAL: return None
        src=np.float32([ka[g.queryIdx] for g in mutual]).reshape(-1,1,2)
        dst=np.float32([kb[g.trainIdx] for g in mutual]).reshape(-1,1,2)
        M,mask=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3)
        if M is None: return None
        inl=int(mask.sum())
        if inl<MIN_INLIER: return None
        sc=float(np.sqrt(M[0,0]**2+M[0,1]**2))
        if abs(sc-1.0)>SCALE_TOL: return None
        # 内点空间分布
        pts=src[mask.ravel()>0].reshape(-1,2)
        if len(pts)<MIN_INLIER: return None
        cells=set()
        for px,py in pts:
            cells.add((min(int(px)//150,1), min(int(py)//150,1)))
        if len(cells)<MIN_CELLS: return None
        return (os.path.basename(a), os.path.basename(b), inl, len(mutual),
                round(sc,3), round(float(M[0,2]),1), round(float(M[1,2]),1))

    pairs=[(i,j) for i in range(i_start,i_end) for j in range(i+1,len(valid))]
    print(f"待匹配 {len(pairs)} 对", flush=True)

    edges=[]; done=0; t0=time.time()
    ex=ThreadPoolExecutor(4)
    for s in range(0,len(pairs),20000):
        chunk=pairs[s:s+20000]
        for r in ex.map(verify, chunk):
            if r: edges.append(r)
        done+=len(chunk)
        if done % 100000 < 20000:
            pickle.dump(edges, open(f"{outdir}/edges_partial.pkl","wb"))
            print(f"  {done}/{len(pairs)} 命中 {len(edges)} {time.time()-t0:.0f}s", flush=True)
    ex.shutdown()
    pickle.dump(edges, open(f"{outdir}/edges.pkl","wb"))
    print(f"分片 {shard} 完成：{len(edges)} 条边", flush=True)

if __name__=="__main__":
    main()
