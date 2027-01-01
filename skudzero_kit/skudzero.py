"""SkudZero: AlphaZero-style self-play training for Skud Pai Sho on your GPU.

It repeats, for as long as you leave it running:
  1. SELF-PLAY  the best network plays itself; every deep search is saved as training data
  2. TRAIN      a "learner" network keeps training on the newest self-play games
  3. TEST       learner vs best; if the learner is clearly better it becomes the new best
  4. YARDSTICK  every new best plays the Champion, to measure progress on a fixed scale

Stop it any time with Ctrl+C. Run the same command again to carry on where it left off.

First time:   py skudzero.py --start skudnet_6x64.pt
After that:   py skudzero.py
Everything is kept in the folder "run" next to this file (data, networks, progress.csv).
"""
import argparse, ctypes, json, math, os, random, shutil, socket, sys, threading, time, zlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_net as T

REC = 176
DEFAULTS = dict(
    gen_positions=100_000,   # new self-play positions per generation
    window=1_000_000,        # train on (at most) the newest this many positions
    reuse=4,                 # each new position is trained on about this many times
    deep=600, quick=100, deep_pct=25, temp_moves=16,   # search sizes (deep moves are the recorded ones)
    test_games=200, test_sims=200, gauge_games=40, need=0.8,
    lr=5e-4, lr_min=5e-5, lr_patience=3, batch=512, games=256, leaves=8, cpuct=1.5, fpu=0.2, noise=0.25,
    champ_pct=0,             # percent of self-play games with the Champion on one side (only SkudZero's moves are recorded)
    ring_inputs=0,           # 1: networks also get the engine's harmony/ring inputs (switching on widens best + learner once; can't be undone)
)

def erf_los(w, l): return 0.5 if w + l == 0 else 0.5 * (1 + math.erf((w - l) / math.sqrt(2 * (w + l))))
def elo(s): s = min(max(s, 1e-3), 1 - 1e-3); return -400 * math.log10(1 / s - 1)
def now(): return time.strftime("%H:%M:%S")

# ---------------- the C++ engine ----------------
FEAT = [None]   # the engine's ring-input function, once an Engine exists
def net_inputs(dec, net, r, turn=None):
    """Network inputs for records r: the 55 board planes, plus the 6 ring planes for networks that take them"""
    x = dec.inputs(r, turn)
    if net.nin > x.shape[1]:
        if FEAT[0] is None: raise RuntimeError("this network needs ring inputs but the engine file has no eng_feats (update spengine)")
        x = T.add_ring(x, r, turn, FEAT[0])
    return x
class Engine:
    def __init__(self):
        name = "spengine.dll" if os.name == "nt" else "libspengine.so"
        self.lib = L = ctypes.CDLL(os.path.join(HERE, name))
        P = ctypes.c_void_p; I = ctypes.c_int; Fl = ctypes.c_float; U = ctypes.c_uint
        L.eng_config.argtypes = [I, I, I, I, Fl, Fl, I, I, Fl]; L.eng_setup.argtypes = [I, I]
        L.eng_start.argtypes = [I, I, I, U, I, I, I, I]; L.eng_collect.argtypes = [I, P, P]; L.eng_collect.restype = I
        L.eng_feed.argtypes = [I, P, P, P, P, P]; L.eng_info.argtypes = [I, P]; L.eng_take.argtypes = [I, I, P]; L.eng_take.restype = I
        self.has_timing = hasattr(L, "eng_timing")
        if self.has_timing: L.eng_timing.argtypes = [P]
        self.has_feats = hasattr(L, "eng_feats")
        if self.has_feats:
            L.eng_feats.argtypes = [P, I, P, I]; FEAT[0] = self.feats
        self.t_last = None
    def feats(self, recs):
        """ring inputs for records (n,176) uint8 -> (n,6,289) uint8, computed by the engine on several threads"""
        out = np.zeros((len(recs), T.RING_PLANES, 289), np.uint8)
        self.lib.eng_feats(recs.ctypes.data, len(recs), out.ctypes.data, max(1, min(8, (os.cpu_count() or 4) // 2)))
        return out
    def timing_line(self):
        """CPU use of the engine since the last call: how many threads are busy on average, and the Champion's share"""
        if not self.has_timing: return None
        b = (ctypes.c_longlong * 6)(); self.lib.eng_timing(b); cur = list(b) + [time.perf_counter_ns()]; last = self.t_last; self.t_last = cur
        if last is None: return None
        wall, busy, champ, calls, tasks = [(cur[i] - last[i]) for i in range(5)]; el = cur[6] - last[6]
        if wall <= 0 or busy <= 0 or el <= 0: return None
        return (f"  engine CPU: search {busy / el:.1f} threads busy on average ({busy / wall:.1f} of {cur[5]} while a group searches),"
                f" Champion moves {champ / el:.1f} threads in the background, {calls} calls")

class Nets:
    """The networks the games use, by slot (0 = best / the one under test, 1 = the one it plays)."""
    def __init__(self, dev):
        self.dev = dev; self.dec = T.Decoder(dev); self.slot = {}; self.tm = {"inputs": 0.0, "net": 0.0, "copy": 0.0, "n": 0}
        self.dtype = torch.float16; self.cl = True; self.tuned = False
        if dev == "cuda": torch.backends.cudnn.benchmark = True   # finds the fastest way to run each batch size once
    @torch.inference_mode()
    def tune(self, net):
        """Time the network on this GPU in each number format and memory layout, and keep the fastest.
        RTX cards are fastest with float16 + channels-last; older GTX cards often aren't."""
        import copy
        best = None; res = []
        for dt, cl in ((torch.float16, True), (torch.float16, False), (torch.float32, True), (torch.float32, False)):
            n2 = copy.deepcopy(net).eval().to(dtype=dt)
            if cl: n2 = n2.to(memory_format=torch.channels_last)
            x = (torch.rand(1024, net.nin, 17, 17, device=self.dev) < 0.1).to(dt)
            if cl: x = x.contiguous(memory_format=torch.channels_last)
            for _ in range(3): n2(x)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(10): n2(x)
            torch.cuda.synchronize(); rate = 10 * 1024 / (time.perf_counter() - t)
            name = ("float16" if dt == torch.float16 else "float32") + (" + channels-last" if cl else "")
            res.append(f"{name} {rate:,.0f}/s")
            if best is None or rate > best[0]: best = (rate, dt, cl, name)
            del n2
        self.dtype, self.cl = best[1], best[2]; self.tuned = True
        print(f"GPU speed test done: using {best[3]}", flush=True)
        speed_log(HERE, [f"GPU speed test: {' | '.join(res)}  -> using {best[3]}"])
    def set(self, slot, net):
        # a separate playing copy in the fastest format for this GPU (float16 is ~10x more accurate than bfloat16 here)
        import copy
        if self.dev == "cuda" and not self.tuned: self.tune(net)
        n2 = copy.deepcopy(net).eval()
        if self.dev == "cuda":
            n2 = n2.to(dtype=self.dtype)
            if self.cl: n2 = n2.to(memory_format=torch.channels_last)
        self.slot[slot] = n2
    def sync(self):
        if self.dev == "cuda": torch.cuda.synchronize()
    @torch.inference_mode()
    def evaluate(self, recs, slots):
        k = len(recs); pad = self.dev == "cuda"; kp = (k + 255) // 256 * 256 if pad else k   # GPU: pad to a multiple of 256 (a handful of batch sizes, each tuned once)
        t0 = time.perf_counter()
        r = torch.from_numpy(recs).to(self.dev); s = torch.from_numpy(slots).to(self.dev)
        OUT = torch.empty(k, 1 + 295 + 289 + 13 + 289, device=self.dev)
        ti = tn = 0.0
        for sl, net in self.slot.items():
            idx = (s == sl).nonzero().squeeze(1); n = len(idx)
            if not n: continue
            rr = r[idx]
            if len(self.slot) == 1: n_pad = kp
            else: n_pad = (n + 255) // 256 * 256 if pad else n
            if n_pad > n: rr = torch.cat([rr, rr[:1].expand(n_pad - n, REC)])
            a = time.perf_counter(); x = net_inputs(self.dec, net, rr)
            if self.dev == "cuda":
                x = x.to(self.dtype)
                if self.cl: x = x.contiguous(memory_format=torch.channels_last)
            self.sync(); b = time.perf_counter(); ti += b - a
            lv, _, fr, to, bt, bc = net(x)
            p = lv[:n].float().softmax(1)
            OUT[idx] = torch.cat([(p[:, 2] - p[:, 0]).unsqueeze(1), fr[:n].float(), to[:n].float(), bt[:n].float(), bc[:n].float()], 1)
            self.sync(); tn += time.perf_counter() - b
        c = time.perf_counter(); o = OUT.cpu().numpy(); d = time.perf_counter()
        self.tm["inputs"] += ti; self.tm["net"] += tn; self.tm["copy"] += (d - c) + (t0 and 0); self.tm["n"] += 1
        return [np.ascontiguousarray(o[:, 0]), np.ascontiguousarray(o[:, 1:296]), np.ascontiguousarray(o[:, 296:585]),
                np.ascontiguousarray(o[:, 585:598]), np.ascontiguousarray(o[:, 598:887])]

class Group:
    """One batch of games in the engine. Two groups run side by side: the CPU searches one while the GPU checks the other."""
    def __init__(self, eng, nets, gid, n, leaves):
        self.e = eng; self.nets = nets; self.g = gid; self.n = n; eng.lib.eng_setup(gid, n)
        self.recs = np.zeros((n * leaves + 8, REC), np.uint8); self.slots = np.zeros(n * leaves + 8, np.int32)
        self.info = np.zeros((n, 8), np.int32); self.out = np.zeros((300, REC), np.uint8); self.evals = 0
        self.tm = {"search": 0.0, "network": 0.0, "feed": 0.0, "steps": 0}
    def p(self, a): return a.ctypes.data_as(ctypes.c_void_p)
    def step(self):
        t0 = time.perf_counter(); k = self.e.lib.eng_collect(self.g, self.p(self.recs), self.p(self.slots)); t1 = time.perf_counter()
        if k:
            V, FR, TO, BT, BC = self.nets.evaluate(self.recs[:k], self.slots[:k]); t2 = time.perf_counter()
            self.e.lib.eng_feed(self.g, self.p(V), self.p(FR), self.p(TO), self.p(BT), self.p(BC)); self.evals += k; t3 = time.perf_counter()
            self.tm["network"] += t2 - t1; self.tm["feed"] += t3 - t2
        self.tm["search"] += t1 - t0; self.tm["steps"] += 1
        if not k: time.sleep(0.003)   # every game here is waiting for a Champion move: don't spin
        return k
    def poll(self):
        self.e.lib.eng_info(self.g, self.p(self.info)); return self.info
    def take(self, i):
        n = self.e.lib.eng_take(self.g, i, self.p(self.out)); return self.out[:n].copy()

# ---- automatic updates: new program files dropped into the laptop's "update" folder are installed by run.bat
UPDATABLE = ("skudzero.py", "spengine.dll", "libspengine.so", "train_net.py")
_upd_last = [0.0]
def _digest(fn):
    import hashlib
    with open(fn, "rb") as f: return hashlib.sha256(f.read()).hexdigest()
def check_update(src, every=60):
    """True (and the new files staged in _update) if src holds a program file that differs from this one. Checked at most once a minute."""
    if time.time() - _upd_last[0] < every: return False
    _upd_last[0] = time.time(); found = []
    try:
        for n in UPDATABLE:
            f = os.path.join(src, n)
            if not os.path.isfile(f) or time.time() - os.path.getmtime(f) < 60: continue   # still being copied in, maybe: wait a minute
            here = os.path.join(HERE, n)
            if os.path.isfile(here) and _digest(here) == _digest(f): continue
            found.append(n)
        if not found: return False
        stage = os.path.join(HERE, "_update"); os.makedirs(stage, exist_ok=True)
        for n in found: shutil.copy(os.path.join(src, n), os.path.join(stage, n + ".tmp")); os.replace(os.path.join(stage, n + ".tmp"), os.path.join(stage, n))
    except Exception as e: print(f"  (couldn't check for updates: {e})", flush=True); return False
    print(f"\n[{now()}] update found: {', '.join(found)} -> saving and restarting to install it", flush=True)
    return True
UPDATE_EXIT = 3
def hard_exit(code):
    """exit at once, without the engine's clean-up (which can wait on background Champion threads on Windows)"""
    sys.stdout.flush()
    if os.name == "nt":
        try: k = ctypes.windll.kernel32; k.TerminateProcess(k.GetCurrentProcess(), code)
        except Exception: pass
    os._exit(code)

def run_groups(groups, manage, stop, tick=None):
    """Run groups in parallel threads until stop() says so; manage(group) restarts finished games etc."""
    err = []
    def work(G):
        try:
            while not stop():
                manage(G)
                if not (G.poll()[:, 0] & (1 - G.info[:, 1])).any(): time.sleep(0.05); continue
                G.step()
        except Exception as e: err.append(e)
    ts = [threading.Thread(target=work, args=(G,), daemon=True) for G in groups]
    for t in ts: t.start()
    try:
        while any(t.is_alive() for t in ts):
            time.sleep(0.2)
            if tick: tick()
    finally:
        if err: raise err[0]

# ---------------- matches ----------------
def match(eng, nets, cfg, n, slotB, label, seed):
    """n games: slot 0 against slotB (another network, or -1 for the Champion). Pairs share an opening with sides swapped."""
    groups = [Group(eng, nets, 2, (n + 1) // 2, cfg["leaves"]), Group(eng, nets, 3, n // 2, cfg["leaves"])]
    res = {"w": 0, "l": 0, "d": 0, "rw": 0, "rl": 0}; lock = threading.Lock(); t0 = time.time(); last = [t0]
    for gi, G in enumerate(groups):
        for i in range(G.n):
            j = gi * groups[0].n + i
            eng.lib.eng_start(G.g, i, 1 if slotB >= 0 else 2, (seed * 7919 + (j // 2) * 104729) & 0xffffffff, j % 2, 0, slotB, 2)
    seen = set()
    def manage(G):
        info = G.poll()
        for i in np.nonzero(info[:, 0] & info[:, 1])[0]:
            if (G.g, i) in seen: continue
            seen.add((G.g, i)); j = (G.g - 2) * groups[0].n + i; side = int(j % 2); w, how = int(info[i, 2]), int(info[i, 3])
            with lock:
                if w == 2: res["d"] += 1
                elif w == side: res["w"] += 1; res["rw"] += int(how == 0)
                else: res["l"] += 1; res["rl"] += int(how == 0)
            G.take(i)
        with lock:
            if time.time() - last[0] > 60:
                last[0] = time.time(); d = res["w"] + res["l"] + res["d"]
                print(f"          {label}: {d} of {n} games played  ({res['w']} won, {res['l']} lost, {res['d']} drawn)", flush=True)
    run_groups(groups, manage, lambda: len(seen) >= n)
    d = res["w"] + res["l"] + res["d"]; res["score"] = (res["w"] + 0.5 * res["d"]) / max(1, d); res["los"] = erf_los(res["w"], res["l"]); res["min"] = (time.time() - t0) / 60
    return res

# ---------------- data ----------------
# every saved position carries which network made it (bytes 170-171) and on which computer (byte 172: 0 = this laptop)
def label(recs, gen, machine):
    if len(recs): recs[:, 170] = gen & 255; recs[:, 171] = (gen >> 8) & 255; recs[:, 172] = machine
    return recs
# self-play games against the Champion ("league" games): SkudZero meets deep ring threats its own self-play never plays
CHAMP_GAMES = {}; LEAGUE = {"w": 0, "l": 0, "d": 0, "rl": 0}
# SkudZero-vs-SkudZero games: how often one side wins by a ring (the sign it has learned rings on its own)
SELF = {"n": 0, "ring": 0}
def start_selfplay(G, i, pct):
    seed = random.getrandbits(32)
    if pct > 0 and random.random() * 100 < pct:
        side = random.getrandbits(1); CHAMP_GAMES[(G.g, i)] = side; G.e.lib.eng_start(G.g, i, 0, seed, side, 0, -1, 0)
    else:
        CHAMP_GAMES.pop((G.g, i), None); G.e.lib.eng_start(G.g, i, 0, seed, 0, 0, 0, 0)
def finish_selfplay(G, i, info, r):
    side = CHAMP_GAMES.pop((G.g, i), None)
    if side is not None:
        if len(r): r[:, 173] = 1                     # byte 173 = 1: from a game against the Champion
        w, how = int(info[i, 2]), int(info[i, 3]); k = "d" if w == 2 else ("w" if w == side else "l"); LEAGUE[k] += 1
        if k == "l" and how == 0: LEAGUE["rl"] += 1
    else:
        SELF["n"] += 1; SELF["ring"] += int(int(info[i, 3]) == 0 and int(info[i, 2]) != 2)
    return r
def self_ring_text():
    return f"{SELF['ring']} of {SELF['n']} SkudZero-vs-SkudZero games won by a ring ({SELF['ring'] / SELF['n'] * 100:.0f}%)" if SELF["n"] else None
def league_note():
    n = LEAGUE["w"] + LEAGUE["l"] + LEAGUE["d"]
    t = f"  | vs Champion in self-play: {LEAGUE['w']}-{LEAGUE['l']}-{LEAGUE['d']} ({LEAGUE['rl']} lost to rings)" if n else ""
    return t + (f"  | self rings: {SELF['ring']}/{SELF['n']}" if SELF["n"] else "")
def fmt_dur(sec):
    sec = max(0, int(sec)); h, m = sec // 3600, (sec % 3600) // 60
    return f"{h}h {m:02d}m" if h else f"{m} min"
def bar(frac, n=20):
    k = max(0, min(n, int(round(frac * n)))); return "[" + "#" * k + "." * (n - k) + "]"
def speed_log(folder, lines):
    """technical speed figures go to a file (Claude reads it), not the screen"""
    try:
        f = os.path.join(folder, "speed.log")
        if os.path.exists(f) and os.path.getsize(f) > 5_000_000: os.replace(f, f + ".old")
        with open(f, "a") as fh: fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n" + "\n".join(lines) + "\n")
    except Exception: pass
def league_line():
    n = LEAGUE["w"] + LEAGUE["l"] + LEAGUE["d"]
    if not n: return None
    t = f"          Champion games so far: SkudZero won {LEAGUE['w']}, lost {LEAGUE['l']} ({LEAGUE['rl']} of the losses to rings)"
    if self_ring_text(): t += f"\n          Rings in its own games: {self_ring_text()}"
    return t
def gen_of(name): return int(name[3:]) if name.startswith("gen") else 0
def machine_id(name): return 1 + zlib.crc32(name.lower().encode()) % 254
class Store:
    def __init__(self, folder):
        self.dir = os.path.join(folder, "data"); os.makedirs(self.dir, exist_ok=True); self.buf = []; self.nbuf = 0
    def files(self): return sorted(f for f in os.listdir(self.dir) if f.endswith(".bin"))
    def add(self, recs):
        if len(recs): self.buf.append(recs); self.nbuf += len(recs)
        if self.nbuf >= 5000: self.flush()
    def flush(self):
        if not self.nbuf: return
        name = os.path.join(self.dir, f"sp_{int(time.time()*1000):015d}.bin"); np.concatenate(self.buf).tofile(name + ".tmp"); os.replace(name + ".tmp", name)
        self.buf = []; self.nbuf = 0
    def newest(self, n):
        out = []; got = 0
        for f in reversed(self.files()):
            a = np.fromfile(os.path.join(self.dir, f), np.uint8).reshape(-1, REC); out.append(a); got += len(a)
            if got >= n: break
        return np.concatenate(out[::-1])[-n:] if out else np.zeros((0, REC), np.uint8)
    def total(self): return sum(os.path.getsize(os.path.join(self.dir, f)) // REC for f in self.files())

# ---------------- training the learner ----------------
def train(learner, opt, data, steps, cfg, dev):
    dec = T.Decoder(dev); d = torch.from_numpy(data).to(dev); n = len(d); learner.train(); t0 = time.time(); tot = {"res": 0.0, "pol": 0.0}
    for st in range(steps):
        r = d[torch.randint(0, n, (cfg["batch"],), device=dev)]; turn = torch.rand(cfg["batch"], device=dev) < 0.5
        x = net_inputs(dec, learner, r, turn); res, score, champ, Tg, has, hasbc = dec.targets(r, turn)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lv, sv, fr, to, bt, bc = learner(x)
        def sce(lg, tg, h): l = -(tg * F.log_softmax(lg.float(), 1)).sum(1); return (l * h.float()).sum() / h.float().sum().clamp(min=1)
        lres = F.cross_entropy(lv.float(), res + 1)
        lpol = sce(fr, Tg["from"], has) + sce(to, Tg["to"], has) + sce(bt, Tg["bt"], has) + 0.5 * sce(bc, Tg["bc"], hasbc)
        loss = lres + 0.5 * lpol
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(learner.parameters(), 2.0); opt.step()
        tot["res"] += lres.item() if st % 50 == 0 else 0; tot["pol"] += lpol.item() if st % 50 == 0 else 0
    k = max(1, (steps + 49) // 50); learner.eval()
    return {"result_loss": tot["res"] / k, "move_loss": tot["pol"] / k, "steps": steps, "min": (time.time() - t0) / 60}

@torch.no_grad()
def precision_check(net, data, dev):
    """Largest difference between the half-precision playing copy and full precision, on a sample of positions."""
    if dev != "cuda" or not len(data): return None
    import copy
    dec = T.Decoder(dev); r = torch.from_numpy(data[np.random.randint(0, len(data), 512)]).to(dev); x = net_inputs(dec, net, r)
    full = copy.deepcopy(net).eval().float(); half = copy.deepcopy(net).eval().to(torch.float16)
    a = full(x); b = half(x.to(torch.float16)); worst = 0.0
    for i in (0, 2, 3, 4, 5):
        if not torch.isfinite(b[i].float()).all(): return float("inf")   # a number got too big for float16
        pa = a[i].float().softmax(1); pb = b[i].float().softmax(1); worst = max(worst, (pa - pb).abs().max().item())
    return worst

# ---------------- main loop ----------------
def helper_main(a, dev):
    """Helper computer: play self-play games with the laptop's current best network and drop them into its incoming folder."""
    src = a.helper; inc = os.path.join(src, "incoming"); name = a.name or socket.gethostname(); mid = machine_id(name)
    cache = os.path.join(HERE, "helper_cache"); os.makedirs(cache, exist_ok=True)
    def read_state():
        with open(os.path.join(src, "state.json")) as f: return json.load(f)
    while True:
        try: S = read_state(); break
        except Exception as e: print(f"can't read the laptop's SkudZero folder yet ({e}); trying again in 30 s", flush=True); time.sleep(30)
    os.makedirs(inc, exist_ok=True)
    cfg = S["cfg"]; eng = Engine(); nets = Nets(dev)
    eng.lib.eng_config(cfg["deep"], cfg["quick"], cfg["deep_pct"], cfg["temp_moves"], cfg["cpuct"], cfg["fpu"], cfg["leaves"], max(1, a.threads // 2), cfg["noise"])
    games = a.games or cfg["games"]; sp = [Group(eng, nets, 0, games // 2, cfg["leaves"]), Group(eng, nets, 1, games // 2, cfg["leaves"])]
    best = None; buf = []; nbuf = [0]; sent = [0]; lock = threading.Lock(); t0 = time.time(); ev0 = 0
    def flush():
        with lock:
            if not nbuf[0]: return
            d = np.concatenate(buf); buf.clear(); n = nbuf[0]; nbuf[0] = 0
        fn = os.path.join(inc, f"{name}_{int(time.time()*1000)}.bin"); tmp = os.path.join(inc, f"{name}.tmp")
        for _ in range(5):
            try: d.tofile(tmp); os.replace(tmp, fn); sent[0] += n; return
            except Exception as e: print(f"  couldn't write to the laptop ({e}); retrying", flush=True); time.sleep(10)
        with lock: buf.insert(0, d); nbuf[0] += n
    upd_src = os.path.join(os.path.dirname(os.path.normpath(src)), "update")
    print(f"helper '{name}' working for {src}", flush=True)
    while True:
        try:
            S = read_state()
            if (S["best"], S.get("best_nin", 55)) != (best, getattr(nets.slot.get(0), "nin", None) if best else None):
                local = os.path.join(cache, S["best"] + ".pt"); shutil.copy(os.path.join(src, "nets", S["best"] + ".pt"), local + ".tmp"); os.replace(local + ".tmp", local)
                net, _ = T.load(local, dev); nets.slot = {}; nets.set(0, net); best = S["best"]; print(f"[{now()[:5]}]  Now playing with {best} (the laptop's current best)", flush=True)
        except Exception as e:
            if best is None: print(f"  waiting for the laptop's network ({e})", flush=True); time.sleep(30); continue
        g = gen_of(best); until = time.time() + 120
        def manage(G):
            info = G.poll()
            for i in range(G.n):
                if info[i, 0] and info[i, 1]:
                    r = label(G.take(i), g, mid)
                    with lock: r = finish_selfplay(G, i, info, r); buf.append(r); nbuf[0] += len(r)
                if not info[i, 0] or info[i, 1]: start_selfplay(G, i, S["cfg"].get("champ_pct", 0))   # follows the laptop's setting
        try:
            run_groups(sp, manage, lambda: time.time() > until)
        except KeyboardInterrupt:
            import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); flush(); print(f"\nStopped. Sent {sent[0]:,} positions in total.", flush=True); hard_exit(0)
        if check_update(upd_src, every=0): flush(); print(f"Sent {sent[0]:,} positions in total.", flush=True); hard_exit(UPDATE_EXIT)
        if nbuf[0] >= 1000: flush()
        el = time.time() - t0; ev = sp[0].evals + sp[1].evals
        print(f"[{now()[:5]}]  Helping with {best}   {sent[0]:,} positions sent to the laptop   {(sent[0]+nbuf[0])/el*3600:,.0f} an hour", flush=True)
        tm = nets.tm; nn_ = max(1, tm["n"]); L = [f"helper {best}: {sent[0]:,} sent, {ev/el:,.0f} network checks/s, {(sent[0]+nbuf[0])/el*3600:,.0f} positions/hour" + league_note(),
             f"  GPU step: preparing positions {tm['inputs']/nn_*1000:.0f} ms, network {tm['net']/nn_*1000:.0f} ms, copying back {tm['copy']/nn_*1000:.0f} ms"]
        for X in sp:
            t2 = X.tm; st = max(1, t2["steps"]); tt = t2["search"] + t2["network"] + t2["feed"]
            L.append(f"  group {X.g}: batch {X.evals/st:,.0f} | search {t2['search']/st*1000:.0f} ms  network {t2['network']/st*1000:.0f} ms  feed {t2['feed']/st*1000:.0f} ms per step | busy {tt/el*100:.0f}% of the time")
        tl = eng.timing_line()
        if tl: L.append(tl)
        speed_log(HERE, L)

def apply_settings(S, cfg, opt=None):
    """Settings changes dropped into the update folder as settings.json (e.g. {"champ_pct": 5}); applied once per new version of the file."""
    f = os.path.join(HERE, "update", "settings.json")
    try:
        if not os.path.isfile(f): return False
        raw = open(f, "rb").read(); h = __import__("hashlib").sha256(raw).hexdigest()
        if S.get("settings_hash") == h: return False
        new = json.loads(raw.decode("utf-8"))
    except Exception as e: print(f"  (settings.json not used: {e})", flush=True); return False
    done = []
    for k, v in new.items():
        if k in DEFAULTS: cfg[k] = type(DEFAULTS[k])(v); done.append(f"{k}={cfg[k]}")
        elif k == "lr_now":
            S["lr_now"] = float(v); S["misses"] = 0; done.append(f"learning rate={S['lr_now']:g}")
            if opt is not None:
                for g in opt.param_groups: g["lr"] = S["lr_now"]
        elif k == "note": pass
        else: print(f"  (settings.json: unknown setting '{k}' ignored)", flush=True)
    S["settings_hash"] = h
    print(f"[{now()}] new settings from the update folder: {', '.join(done) or 'none'}" + (f"  ({new['note']})" if "note" in new else ""), flush=True)
    return True

def main():
    ap = argparse.ArgumentParser(description="SkudZero self-play training")
    ap.add_argument("--start", help="network to start from (.pt from train_net.py); only needed the first time")
    ap.add_argument("--folder", default=os.path.join(HERE, "run"))
    ap.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 8) - 2), help="CPU threads for the searches")
    ap.add_argument("--helper", help="helper computer: the laptop's shared run folder, e.g. \\\\LAPTOP\\skudzero\\run")
    ap.add_argument("--name", help="this helper's name (default: the computer's name)")
    for k, v in DEFAULTS.items(): ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU (very slow: is the GPU set up?)")
    if a.helper: return helper_main(a, dev)
    os.makedirs(os.path.join(a.folder, "nets"), exist_ok=True); sf = os.path.join(a.folder, "state.json")
    if os.path.exists(sf):
        with open(sf) as f: S = json.load(f)
        print(f"carrying on: generation {S['gen']}, best = {S['best']}")
    else:
        if not a.start: sys.exit("First run: say which network to start from, e.g.  py skudzero.py --start skudnet_6x64.pt")
        S = {"gen": 1, "best": "gen0000", "cfg": dict(DEFAULTS), "history": [], "selfplay": 0, "since_train": 0}
        shutil.copy(a.start, os.path.join(a.folder, "nets", "gen0000.pt")); shutil.copy(a.start, os.path.join(a.folder, "nets", "learner.pt"))
        sk = os.path.splitext(a.start)[0] + ".skudnet"
        if os.path.exists(sk): shutil.copy(sk, os.path.join(a.folder, "nets", "gen0000.skudnet"))
    cfg = S["cfg"]
    for k in DEFAULTS:
        v = getattr(a, k)
        if v is not None: cfg[k] = v
    with open(sf, "w") as f: json.dump(S, f, indent=1)
    netp = lambda n: os.path.join(a.folder, "nets", n + ".pt")
    def save_state():
        with open(sf + ".tmp", "w") as f: json.dump(S, f, indent=1)
        os.replace(sf + ".tmp", sf)
    log = os.path.join(a.folder, "progress.csv")
    if not os.path.exists(log): 
        with open(log, "w") as f: f.write("time,generation,new_net,vs,wins,losses,draws,score,elo,promoted,champion_score,champion_record,positions_total,result_loss,move_loss\n")

    eng = Engine(); nets = Nets(dev); store = Store(a.folder)
    eng.lib.eng_config(cfg["deep"], cfg["quick"], cfg["deep_pct"], cfg["temp_moves"], cfg["cpuct"], cfg["fpu"], cfg["leaves"], max(1, a.threads // 2), cfg["noise"])
    best, _ = T.load(netp(S["best"]), dev); learner, ck = T.load(netp("learner"), dev)
    opt = torch.optim.AdamW(learner.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    if "opt" in ck:
        try: opt.load_state_dict(ck["opt"])
        except Exception: pass
    # learning rate: starts at cfg lr; halves by itself after lr_patience generations in a row with no new best
    if a.lr is not None or "lr_now" not in S:
        S["lr_now"] = cfg["lr"]; S["misses"] = 0
        if a.lr is None:   # first run with this feature: count the generations that already missed
            for h in reversed(S["history"]):
                if h.get("promoted"): break
                S["misses"] += 1
            S["misses"] = min(S["misses"], cfg.get("lr_patience", 3) - 1)
    for g in opt.param_groups: g["lr"] = S["lr_now"]
    if apply_settings(S, cfg, opt): save_state()
    def ring_upgrade():
        """ring_inputs switched on: give best and learner the 6 extra input planes (zero weights, so both play exactly as before)"""
        nonlocal best, learner, opt
        if not cfg.get("ring_inputs") or best.nin != 55: return
        if not eng.has_feats: print("  ring_inputs is on but this engine file has no ring inputs: update spengine first", flush=True); return
        shutil.copy(netp(S["best"]), netp(S["best"] + "_55inputs")); shutil.copy(netp("learner"), netp("learner_55inputs"))   # backups to go back to
        best = T.widen_inputs(best, T.RING_PLANES)
        torch.save({"model": best.state_dict(), "nin": best.nin, "ch": best.c, "blocks": best.nblocks, "v": 3}, netp(S["best"]))
        T.export_skudnet(best, os.path.join(a.folder, "nets", S["best"] + ".skudnet")); best.to(dev)
        if learner.nin == 55:
            sd = opt.state_dict(); learner = T.widen_inputs(learner, T.RING_PLANES)
            for st_ in sd["state"].values():     # Adam's running averages for the stem weights get zero rows for the new planes
                for k in ("exp_avg", "exp_avg_sq"):
                    v = st_.get(k)
                    if v is not None and v.dim() == 4 and v.shape[1] == 55: st_[k] = torch.cat([v, torch.zeros(v.shape[0], T.RING_PLANES, *v.shape[2:], device=v.device, dtype=v.dtype)], 1)
            opt = torch.optim.AdamW(learner.parameters(), lr=S["lr_now"], weight_decay=1e-4)
            try: opt.load_state_dict(sd)
            except Exception as e: print(f"  (optimizer state not carried over: {e})", flush=True)
            for g in opt.param_groups: g["lr"] = S["lr_now"]
            torch.save({"model": learner.state_dict(), "nin": learner.nin, "ch": learner.c, "blocks": learner.nblocks, "v": 3, "opt": opt.state_dict()}, netp("learner"))
        S["best_nin"] = best.nin; save_state()
        print(f"[{now()}] Ring inputs switched on: {S['best']} and the learner now take {best.nin} input planes (they play exactly as before until training uses the new ones)", flush=True)
    ring_upgrade()
    print(f"network {best.nblocks}x{best.c}, {best.nin} input planes; {store.total():,} self-play positions on disk; threads {a.threads}")

    if not S["history"] and "gauge0" not in S and cfg["gauge_games"]:   # where the starting network stands against the Champion
        eng.lib.eng_config(cfg["test_sims"], 0, 100, 0, cfg["cpuct"], cfg["fpu"], cfg["leaves"], max(1, a.threads // 2), 0)
        nets.set(0, best); print(f"[{now()}] start: {S['best']} vs the Champion, {cfg['gauge_games']} games")
        g = match(eng, nets, cfg, cfg["gauge_games"], -1, "vs Champion", 999); S["gauge0"] = g; save_state()
        print(f"  vs Champion: {g['w']}-{g['l']}-{g['d']} ({g['score']*100:.0f}%)")

    sp = [None, None]
    while True:
        if apply_settings(S, cfg, opt): save_state()
        ring_upgrade()
        gen = S["gen"]
        # 1. self-play with the best network
        eng.lib.eng_config(cfg["deep"], cfg["quick"], cfg["deep_pct"], cfg["temp_moves"], cfg["cpuct"], cfg["fpu"], cfg["leaves"], max(1, a.threads // 2), cfg["noise"])
        nets.slot = {}; nets.set(0, best)
        if sp[0] is None:
            sp = [Group(eng, nets, 0, cfg["games"] // 2, cfg["leaves"]), Group(eng, nets, 1, cfg["games"] // 2, cfg["leaves"])]
        need = cfg["gen_positions"] - S["since_train"]; got = [0]; t0 = time.time(); last = [t0]; lock = threading.Lock(); games = [0]
        print(f"\n[{now()[:5]}]  Generation {gen} started: self-play with {S['best']}, {max(0, need):,} positions to go", flush=True)
        for k in LEAGUE: LEAGUE[k] = 0
        for k in SELF: SELF[k] = 0
        last_lg = [time.time()]
        base = [(X.evals, dict(X.tm)) for X in sp]; nbase = dict(nets.tm)   # speed figures count from the start of this generation
        def manage(G):
            info = G.poll()
            for i in range(G.n):
                if info[i, 0] and info[i, 1]:
                    r = G.take(i)
                    with lock: r = finish_selfplay(G, i, info, label(r, gen_of(S["best"]), 0)); store.add(r); got[0] += len(r); games[0] += 1
                if (not info[i, 0] or info[i, 1]) and got[0] < need:
                    start_selfplay(G, i, cfg.get("champ_pct", 0))
            with lock:
                if time.time() - last[0] > 120:
                    last[0] = time.time(); el = time.time() - t0; ev = sp[0].evals + sp[1].evals - base[0][0] - base[1][0]
                    try:   # status for Claude's check-ins: how far this generation is and how fast it's going
                        st_ = {"time": time.time(), "gen": gen, "phase": "self-play", "done": got[0], "need": need, "per_hour": got[0] / el * 3600, "helper": helped[0], "best": S["best"], "lr_now": S["lr_now"]}
                        with open(os.path.join(a.folder, "status.json.tmp"), "w") as f: json.dump(st_, f)
                        os.replace(os.path.join(a.folder, "status.json.tmp"), os.path.join(a.folder, "status.json"))
                    except Exception: pass
                    ph = got[0] / el * 3600; left = (need - got[0]) / ph * 3600 if ph > 0 else 0
                    print(f"[{now()[:5]}]  Gen {gen} self-play {bar(got[0] / max(1, need))} {got[0] / max(1, need) * 100:3.0f}%   {got[0]:,} of {need:,}   {ph:,.0f} an hour   about {fmt_dur(left)} left", flush=True)
                    if time.time() - last_lg[0] > 600 and league_line(): last_lg[0] = time.time(); print(league_line(), flush=True)
                    tm = {k: nets.tm[k] - nbase[k] for k in nbase}; nn_ = max(1, tm["n"])
                    L = [f"gen {gen}: {got[0]:,}/{need:,} positions, {games[0]} games, {ev/el:,.0f} network checks/s, {ph:,.0f} positions/hour, {helped[0]:,} from helpers" + league_note(),
                         f"  GPU step: preparing positions {tm['inputs']/nn_*1000:.0f} ms, network {tm['net']/nn_*1000:.0f} ms, copying back {tm['copy']/nn_*1000:.0f} ms"]
                    for X, (e0, t0x) in zip(sp, base):
                        tm = {k: X.tm[k] - t0x[k] for k in t0x}; tt = max(1e-9, tm["search"] + tm["network"] + tm["feed"]); st = max(1, tm["steps"])
                        L.append(f"  group {X.g}: batch {(X.evals - e0)/st:,.0f} | search {tm['search']/st*1000:.0f} ms  network {tm['network']/st*1000:.0f} ms  feed {tm['feed']/st*1000:.0f} ms per step | busy {tt/el*100:.0f}% of the time")
                    tl = eng.timing_line()
                    if tl: L.append(tl)
                    speed_log(a.folder, L)
        inc = os.path.join(a.folder, "incoming"); os.makedirs(inc, exist_ok=True); last_in = [0.0]; helped = [0]
        upd = [False]
        def absorb():   # games from helper computers: keep those from recent networks, count them toward this generation
            if not upd[0] and check_update(os.path.join(HERE, "update")): upd[0] = True
            if time.time() - last_in[0] < 30: return
            last_in[0] = time.time(); bg = gen_of(S["best"])
            for f in sorted(os.listdir(inc)):
                if not f.endswith(".bin"): continue
                src = os.path.join(inc, f)
                try: d = np.fromfile(src, np.uint8).reshape(-1, REC)
                except Exception: continue
                g = d[:, 170].astype(int) + 256 * d[:, 171].astype(int); d = d[g >= bg - 1]
                with lock:
                    if len(d): store.add(d); got[0] += len(d); helped[0] += len(d)
                try: os.remove(src)
                except Exception: pass
        try:
            run_groups(sp, manage, lambda: got[0] >= need or upd[0], tick=absorb)
        except KeyboardInterrupt:
            import signal; signal.signal(signal.SIGINT, signal.SIG_IGN)   # finish saving even if Ctrl+C is pressed again
            with lock: store.flush(); S["since_train"] += got[0]; S["selfplay"] += got[0]; save_state()
            print("\nStopped. Run the same command to carry on.", flush=True); hard_exit(0)
        with lock: store.flush(); S["since_train"] += got[0]; S["selfplay"] += got[0]; save_state()
        sp_info = {"min": (time.time() - t0) / 60, "got": got[0], "helped": helped[0], "league": dict(LEAGUE), "self_rings": dict(SELF)}
        if upd[0]: print("Saved. Restarting with the update...", flush=True); hard_exit(UPDATE_EXIT)

        if apply_settings(S, cfg, opt): save_state()
        try:
            # 2. train the learner on the newest games
            data = store.newest(cfg["window"]); steps = max(50, int(S["since_train"] * cfg["reuse"] / cfg["batch"]))
            print(f"[{now()[:5]}]  Gen {gen} training the learner on the newest {len(data):,} positions ...", flush=True)
            tr = train(learner, opt, data, steps, cfg, dev)
            pc = precision_check(learner, data, dev); del data
            if pc is not None:
                speed_log(a.folder, [f"gen {gen}: half-precision check, largest difference {pc:.4f}"])
                if pc >= 0.02: print(f"          WARNING: half-precision check difference {pc:.4f} is larger than expected (Claude will look)", flush=True)
            torch.save({"model": learner.state_dict(), "nin": learner.nin, "ch": learner.c, "blocks": learner.nblocks, "v": 3, "opt": opt.state_dict()}, netp("learner"))
            S["since_train"] = 0; save_state()


            # 3. test: learner vs best
            eng.lib.eng_config(cfg["test_sims"], 0, 100, 0, cfg["cpuct"], cfg["fpu"], cfg["leaves"], max(1, a.threads // 2), 0)
            nets.slot = {}; nets.set(0, learner); nets.set(1, best)
            print(f"[{now()[:5]}]  Gen {gen} test: learner vs {S['best']}, {cfg['test_games']} games", flush=True)
            t = match(eng, nets, cfg, cfg["test_games"], 1, "test", gen)
            promoted = t["score"] > 0.5 and t["los"] >= cfg["need"]

            lr_was = S["lr_now"]
            if promoted: S["misses"] = 0
            else:
                S["misses"] = S.get("misses", 0) + 1
                if S["misses"] >= cfg.get("lr_patience", 3) and S["lr_now"] > cfg.get("lr_min", 5e-5) * 1.001:
                    S["lr_now"] = max(cfg.get("lr_min", 5e-5), S["lr_now"] / 2); S["misses"] = 0
                    for g2 in opt.param_groups: g2["lr"] = S["lr_now"]
                    print(f"  {cfg.get('lr_patience', 3)} generations without a new best: learning rate lowered {lr_was:g} -> {S['lr_now']:g}", flush=True)
                elif S["misses"] >= cfg.get("lr_patience", 3):
                    print(f"  still no new best at the smallest learning rate ({S['lr_now']:g}): time to look at a bigger network", flush=True)
            g = None; name = f"gen{gen:04d}"
            if promoted:
                torch.save({"model": learner.state_dict(), "nin": learner.nin, "ch": learner.c, "blocks": learner.nblocks, "v": 3}, netp(name))
                T.export_skudnet(learner, os.path.join(a.folder, "nets", name + ".skudnet"))
                old = S["best"]; S["best"] = name; best, _ = T.load(netp(name), dev)
                if cfg["gauge_games"]:   # 4. the yardstick: the new best against the Champion
                    nets.slot = {}; nets.set(0, best); print(f"[{now()[:5]}]  Gen {gen} yardstick: {name} vs the Champion, {cfg['gauge_games']} games", flush=True)
                    g = match(eng, nets, cfg, cfg["gauge_games"], -1, "vs Champion", 1000 + gen)
            else: old = S["best"]
            S["history"].append({"gen": gen, "lr": lr_was, "vs": old, "w": t["w"], "l": t["l"], "d": t["d"], "score": t["score"], "los": t["los"], "promoted": promoted, "best": S["best"], "gauge": g, "self_rings": (locals().get("sp_info") or {}).get("self_rings"), "t": time.time(), **tr})
            gs = f"{g['score']:.3f}" if g else ""; gr = f"{g['w']}-{g['l']}-{g['d']}" if g else ""
            with open(log, "a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M')},{gen},{name if promoted else 'learner'},{old},{t['w']},{t['l']},{t['d']},{t['score']:.3f},{elo(t['score']):.0f},{int(promoted)},{gs},{gr},{S['selfplay']},{tr['result_loss']:.4f},{tr['move_loss']:.4f}\n")
            S["gen"] = gen + 1; save_state()
            try:
                W = 66; si = locals().get("sp_info") or {}
                print("\n" + "=" * W, flush=True); print(f"  GENERATION {gen} DONE".center(W), flush=True); print("=" * W, flush=True)
                print(f"  Test vs {old}:  {t['w']} won, {t['l']} lost, {t['d']} drawn  ({t['score']*100:.1f}%)", flush=True)
                print(f"     -> {'NEW BEST: ' + name + ' takes over self-play' if promoted else 'not better: ' + old + ' stays the best'}", flush=True)
                if g: print(f"  Yardstick vs the Champion:  {g['w']} won, {g['l']} lost, {g['d']} drawn  ({g['score']*100:.0f}%)   lost {g.get('rl', 0)} to rings", flush=True)
                lg = si.get("league") or {}
                if lg and lg.get("w", 0) + lg.get("l", 0) + lg.get("d", 0): print(f"  Champion games in self-play:  won {lg['w']}, lost {lg['l']}  ({lg['rl']} of the losses to rings)", flush=True)
                sr = si.get("self_rings") or {}
                if sr.get("n"): print(f"  Rings in its own games:  {sr['ring']} of {sr['n']} won by a ring  ({sr['ring'] / sr['n'] * 100:.1f}%)", flush=True)
                print(f"  Training:  move loss {tr['move_loss']:.3f}   result loss {tr['result_loss']:.3f}   learning rate {lr_was:g}", flush=True)
                if si.get('got'): print(f"  Self-play:  {si['got']:,} positions in {fmt_dur(si['min'] * 60)}" + (f"  ({si['helped'] / max(1, si['got']) * 100:.0f}% from the desktop)" if si.get("helped") else ""), flush=True)
                if S["lr_now"] != lr_was: print(f"  Learning rate changed: {lr_was:g} -> {S['lr_now']:g}", flush=True)
                print("=" * W + "\n", flush=True)
            except Exception as e: print(f"  (summary not shown: {e})", flush=True)
        except KeyboardInterrupt:
            import signal; signal.signal(signal.SIGINT, signal.SIG_IGN)   # finish saving even if Ctrl+C is pressed again
            save_state(); print("\nStopped. Run the same command to carry on.", flush=True); hard_exit(0)

if __name__ == "__main__":
    main()
