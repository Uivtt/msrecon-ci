"""CI 分片聚类 v3：三级筛选，目标准确率 99.99%。

阶段1 粗筛  缩略图梯度方向直方图，秒级排除 ~90% 候选对
阶段2 SIFT  双向互检 + 内点空间分布（低成本过滤）
阶段3 像素  用 M 把 B warp 到 A 坐标系，重叠区差异中位数 < 阈值才接受
"""
import cv2, glob, sys, os, pickle, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

NF=260            # SIFT 特征数（原 400，降维提速）
MIN_GOOD=20
MIN_MUTUAL=16
MIN_INLIER=26
MIN_CELLS=4
SCALE_TOL=0.02
PIX_MAE=18.0      # 像素级验证阈值（中位数 MAE）
COARSE_SIM=0.55   # 粗筛余弦下限

def extract(p):
    g=cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if g is None: return None
    k,d=cv2.SIFT_create(nfeatures=NF).detectAndCompute(g,None)
    if d is None or len(k)<20: return None
    return (p, np.float32([x.pt for x in k]), d)

def coarse_feat(p):
    """缩略图梯度方向直方图（8 bin），归一化后用于余弦粗筛"""
    g=cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if g is None: return None
    g=cv2.resize(g,(64,64),interpolation=cv2.INTER_AREA)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    mag=np.sqrt(gx*gx+gy*gy); ang=np.arctan2(gy,gx)
    hist=np.zeros(8,np.float32)
    for i in range(8):
        lo=-np.pi+i*np.pi/4; hi=lo+np.pi/4
        hist[i]=mag[(ang>=lo)&(ang<hi)].sum()
    n=np.linalg.norm(hist)
    return hist/n if n>0 else None

def pixel_verify(pa, pb, M):
    """把 B warp 到 A 坐标系，返回重叠区差异的中位数"""
    a=cv2.imread(pa); b=cv2.imread(pb)
    if a is None or b is None: return 999.0
    Minv=cv2.invertAffineTransform(M)
    warped=cv2.warpAffine(b, Minv, (a.shape[1],a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0,0,0))
    valid=cv2.warpAffine(np.full(b.shape[:2],255,np.uint8), Minv, (a.shape[1],a.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)>200
    if valid.sum()<5000: return 999.0
    diff=np.abs(warped.astype(np.float32)-a.astype(np.float32)).mean(axis=2)
    return float(np.median(diff[valid]))

def main():
    bgdir=sys.argv[1]; outdir=sys.argv[2]
    shard=int(sys.argv[sys.argv.index("--shard")+1])
    total=int(sys.argv[sys.argv.index("--total")+1])
    os.makedirs(outdir, exist_ok=True)

    files=sorted(glob.glob(os.path.join(bgdir,"*.png")))
    n=len(files)
    print(f"共 {n} 张，分片 {shard}/{total}", flush=True)

    t0=time.time()
    items=[None]*n; coarse=[None]*n
    with ThreadPoolExecutor(4) as ex:
        for i,r in enumerate(ex.map(extract, files)): items[i]=r
        for i,r in enumerate(ex.map(coarse_feat, files)): coarse[i]=r
    valid=[]; cvec=[]
    for it,cv_ in zip(items,coarse):
        if it and cv_ is not None:
            valid.append(it); cvec.append(cv_)
    V=len(valid)
    C=np.array(cvec) if cvec else np.zeros((0,8),np.float32)
    print(f"特征完成 {V} 张 {time.time()-t0:.0f}s", flush=True)

    i_start = shard * V // total
    i_end   = (shard+1) * V // total
    print(f"负责 i ∈ [{i_start},{i_end})", flush=True)

    bf=cv2.BFMatcher()
    def verify(pair):
        i,j=pair
        # 阶段1 粗筛
        sim=float(C[i]@C[j])
        if sim<COARSE_SIM: return None
        # 阶段2 SIFT
        a,ka,da=valid[i]; b,kb,db=valid[j]
        try:
            m_ab=bf.knnMatch(da,db,k=2); m_ba=bf.knnMatch(db,da,k=2)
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
        pts=src[mask.ravel()>0].reshape(-1,2)
        cells=set((min(int(px)//150,1),min(int(py)//150,1)) for px,py in pts)
        if len(cells)<MIN_CELLS: return None
        # 阶段3 像素级
        mae=pixel_verify(a,b,M)
        if mae>PIX_MAE: return None
        return (os.path.basename(a), os.path.basename(b), inl, len(mutual),
                round(sc,3), round(float(M[0,2]),1), round(float(M[1,2]),1), round(mae,2))

    pairs=[(i,j) for i in range(i_start,i_end) for j in range(i+1,V)]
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
