"""长时间采集：断点续采 + 异常自愈 + 进度落盘。
用法: python -u collect_long.py [目标对数] [刷新间隔下限秒]"""
import json, time, random, string, hashlib, base64, sys, os, traceback
from pathlib import Path
from playwright.sync_api import sync_playwright
import requests

TARGET   = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
GAP_MIN  = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
# CI 单 job 上限 6h，留 30min 给安装+上传
DEADLINE_H = float(os.environ.get("COLLECT_DEADLINE_H", "6"))
SHARD      = os.environ.get("COLLECT_SHARD", "0")
OUT      = Path("raw")
(OUT/"bg").mkdir(parents=True, exist_ok=True)
(OUT/"pz").mkdir(parents=True, exist_ok=True)
META     = OUT/"meta.jsonl"
STAT     = OUT/"progress.json"
UA = ("Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36")
REG = "https://modelscope.ai/register"

seen = set()
if META.exists():
    for line in META.read_text(errors="ignore").splitlines():
        try: seen.add(json.loads(line)["h"])
        except Exception: pass
print(f"已有 {len(seen)} 对，目标 {TARGET}，deadline={DEADLINE_H}h，shard={SHARD}", flush=True)

DUMP = """() => {
  const g = id => { const e=document.getElementById(id); return e?e.src:null };
  return {bg:g('aliyunCaptcha-img'), pz:g('aliyunCaptcha-puzzle'),
          popup: !!document.querySelector('#aliyunCaptcha-window-popup')};
}"""

def load(src):
    if not src: return None
    if src.startswith("data:image"):
        try: return base64.b64decode(src.split(",",1)[1])
        except Exception: return None
    try:
        r = requests.get(src, timeout=20,
                         headers={"User-Agent":UA, "Referer":REG})
        return r.content if r.status_code==200 else None
    except Exception:
        return None

def wait_imgs(pg, tmo=12):
    t0=time.time()
    while time.time()-t0 < tmo:
        d = pg.evaluate(DUMP)
        if d.get("bg") and d.get("pz"):
            return d
        time.sleep(0.4)
    return None

def open_popup(pg):
    for attempt in range(2):
        tag = "".join(random.choices(string.ascii_lowercase+string.digits,k=8))
        pg.goto(REG, wait_until="networkidle", timeout=60000)
        pg.wait_for_timeout(900)
        pg.fill('input[placeholder="Enter Username"]', "u"+tag)
        pg.fill('input[placeholder="Enter Email"]', f"{tag}@sharklasers.com")
        pg.fill('input[placeholder="Enter Password"]', "Aa123456!xyz")
        pg.check('input[type="checkbox"]')
        try:
            pg.click('#aliyun-captcha-h5-intl-register-btn-btn', timeout=8000)
            pg.wait_for_selector('#aliyunCaptcha-window-popup', timeout=15000, state="attached")
            pg.wait_for_timeout(int(random.uniform(1800,2600)))
            return True
        except Exception:
            continue
    return False

def session_loop(pg, tid, budget):
    """返回本轮新增数；budget 为本轮最多采多少"""
    got = 0
    if not open_popup(pg):
        print(f"[t{tid}] 弹窗失败", flush=True)
        return got
    for i in range(budget):
        d = wait_imgs(pg)
        if not d:
            print(f"[t{tid}] 图片未就绪", flush=True)
            if not open_popup(pg): break
            continue
        bgb, pzb = load(d["bg"]), load(d["pz"])
        if not bgb or not pzb:
            print(f"[t{tid}] 下载失败", flush=True)
            break
        h = hashlib.md5(bgb).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            (OUT/"bg"/f"{h}.png").write_bytes(bgb)
            (OUT/"pz"/f"{h}.png").write_bytes(pzb)
            META.open("a").write(json.dumps(
                {"h":h,"bg":len(bgb),"pz":len(pzb),"ts":int(time.time())})+"\n")
            got += 1
            n = len(seen)
            if n % 10 == 0 or i < 3:
                STAT.write_text(json.dumps({"count":n,"target":TARGET,
                                            "ts":int(time.time())}))
                print(f"[t{tid}] {n}/{TARGET}", flush=True)
        # 刷新
        try:
            pg.click("#aliyunCaptcha-btn-refresh", timeout=8000)
        except Exception:
            if not open_popup(pg): break
            continue
        time.sleep(random.uniform(GAP_MIN, GAP_MIN+2.0))
    return got

def worker(idx, budget, result):
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--no-sandbox",
                "--disable-blink-features=AutomationControlled"])
            ctx = b.new_context(viewport={"width":412,"height":915},
                device_scale_factor=2.625, is_mobile=True, has_touch=True,
                locale="en-US", timezone_id="Asia/Singapore", user_agent=UA)
            ctx.add_init_script(
                "Object.defineProperty(navigator,'webdriver',{get:()=>undefined});")
            pg = ctx.new_page()
            result[idx] = session_loop(pg, idx, budget)
            b.close()
    except Exception as e:
        print(f"[t{idx}] 异常 {type(e).__name__}: {str(e)[:100]}", flush=True)
        result[idx] = 0

if __name__ == "__main__":
    if len(seen) >= TARGET:
        print("目标已达成", flush=True); sys.exit(0)
    deadline = time.time() + DEADLINE_H*3600
    round_no = 0
    while len(seen) < TARGET and time.time() < deadline:
        round_no += 1
        need = TARGET - len(seen)
        print(f"\n--- 第 {round_no} 轮，还差 {need} ---", flush=True)
        session_loop_round = min(need, 400)
        try:
            with sync_playwright() as p:
                b = p.chromium.launch(args=["--no-sandbox",
                    "--disable-blink-features=AutomationControlled"])
                ctx = b.new_context(viewport={"width":412,"height":915},
                    device_scale_factor=2.625, is_mobile=True, has_touch=True,
                    locale="en-US", timezone_id="Asia/Singapore", user_agent=UA)
                ctx.add_init_script(
                    "Object.defineProperty(navigator,'webdriver',{get:()=>undefined});")
                pg = ctx.new_page()
                n = session_loop(pg, 0, session_loop_round)
                b.close()
                print(f"本轮 +{n}，累计 {len(seen)}", flush=True)
        except Exception:
            traceback.print_exc()
            time.sleep(10)
    STAT.write_text(json.dumps({"count":len(seen),"target":TARGET,
                                "done":len(seen)>=TARGET,"ts":int(time.time())}))
    print(f"结束，共 {len(seen)} 对", flush=True)
