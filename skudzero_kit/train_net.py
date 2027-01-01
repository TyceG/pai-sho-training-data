"""SkudLab network trainer, version 3 (GPU).

A residual network for Skud Pai Sho, sized to run inside SkudLab's browsers, that learns
  - who is winning (value), and
  - the whole move: where from (or which flower is planted), where to, and the harmony bonus (which tile, where).
It learns from SkudLab positions: Champion games (the move played) and self-play games (how the search
shared out its visits). Each check reports, on games it never trained on:
  picks winner (vs the Champion's 3-move search), and move match (top guess = the move actually chosen).

Usage:  py train_net.py [data files ...] [--blocks 6] [--ch 64] [--name skudnet_6x64] [--from old.pt]
        no data files: every skudlab-positions-*.zip in Downloads (duplicates are skipped)
Writes  <name>.pt      (for more training, matches and self-play on this computer)
        <name>.skudnet (for SkudLab: load it on the Weights page)
Stop any time with Ctrl+C: the best version so far is already saved.
"""
import argparse, glob, os, struct, sys, time, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REC, G, NC = 176, 17, 289
NFROM, NBT = NC + 6, 13          # from: 289 squares + 6 flower types planted from reserve; bonus kinds
# bonus kinds: 0 none, 1-4 accent (Rock, Wheel, Knotweed, Boat), 5 White Lotus, 6 Orchid, 7-12 basic flower (by type)

def board_points():
    pts = []
    for l in range(361):
        x, y = l % 19 - 9, l // 19 - 9
        w = 8 if abs(y) <= 4 else 12 - abs(y)
        if abs(y) <= 8 and abs(x) <= w:
            pts.append((x, y))
    return pts
PTS = board_points(); assert len(PTS) == 249
PT2CELL = np.full(256, -1, np.int64)
for c, (x, y) in enumerate(PTS): PT2CELL[c] = (y + 8) * G + (x + 8)
L2CELL = np.full(361, -1, np.int64)
for l in range(361):
    x, y = l % 19 - 9, l // 19 - 9
    if abs(x) <= 8 and abs(y) <= 8: L2CELL[l] = (y + 8) * G + (x + 8)
VALID = np.zeros(NC, np.float32)
for c in range(249): VALID[PT2CELL[c]] = 1

# ---------------- records -> network inputs and targets (on the GPU) ----------------
class Decoder:
    NIN = 55
    def __init__(self, dev):
        self.dev = dev
        self.pt2cell = torch.tensor(PT2CELL, device=dev)
        self.l2cell = torch.tensor(L2CELL, device=dev)
        self.valid = torch.tensor(VALID, device=dev)
        ids = torch.arange(48, device=dev); self.owner = ids // 24; self.k = ids % 24
        self.base = torch.where(self.k < 18, self.k // 3, torch.where(self.k == 18, torch.tensor(6, device=dev), torch.tensor(7, device=dev)))
        ys, xs = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")
        xs = (xs - 8).float() / 8; ys = (ys - 8).float() / 8
        self.coords = torch.stack([xs, ys, xs.abs(), ys.abs(), (xs ** 2 + ys ** 2).sqrt() / 1.42, self.valid.view(G, G)])

    def inputs(self, r, turn=None):
        B = r.shape[0]; dev = self.dev; r = r.long()
        place = r[:, :48]; stm = r[:, 50] & 1
        own_acc = torch.stack([r[:, 48], r[:, 49]], 1).gather(1, self.owner.expand(B, 48))
        sh = (2 * (self.k - 20)).clamp(min=0)
        typ = torch.where(self.k >= 20, 8 + ((own_acc >> sh) & 3), self.base.expand(B, 48))
        rel = (self.owner.unsqueeze(0) != stm.unsqueeze(1)).long()
        plane = rel * 12 + typ
        x = torch.zeros(B, self.NIN, NC, device=dev)
        onb = place < 249; cell = self.pt2cell[place.clamp(max=255)]
        bi = torch.arange(B, device=dev).unsqueeze(1).expand(B, 48)
        x[bi[onb], plane[onb], cell[onb]] = 1.0
        res = torch.zeros(B, 24, device=dev); inr = place == 250
        res.index_put_((bi[inr], plane[inr]), torch.ones(int(inr.sum()), device=dev), accumulate=True)
        x[:, 24:48, :] = (res / 3.0).unsqueeze(2) * self.valid
        x = x.view(B, self.NIN, G, G)
        if turn is not None and bool(turn.any()): x[turn] = x[turn].flip(2, 3)
        x[:, 48:54] = self.coords * self.valid.view(1, G, G)     # nothing outside the board is ever non-zero
        x[:, 54] = (r[:, 51].float() / 150.0).view(B, 1, 1) * self.valid.view(1, G, G)
        return x

    def move_parts(self, r, m0):
        """split moves (10 bytes starting at column m0) into: from index, to cell, bonus kind, bonus cell (-1 = none / unknown)"""
        r = r.long(); B = r.shape[0]
        b0 = r[:, m0]; pl = b0 & 1; bk = (b0 >> 1) & 3; mid = r[:, m0 + 1]
        i16 = lambda c: (r[:, c] | (r[:, c + 1] << 8)).to(torch.int16).long()
        to, bid, bl = i16(m0 + 2), i16(m0 + 4), i16(m0 + 6)
        ok = (b0 != 255) & (to >= 0) & (to < 361)
        tile_place = r.gather(1, mid.clamp(0, 47).unsqueeze(1)).squeeze(1)        # where the moved tile stands now
        fcell = self.pt2cell[tile_place.clamp(max=255)]
        frm = torch.where(pl == 1, NC + mid.clamp(0, 5), fcell)
        ok = ok & ((pl == 1) | ((mid < 48) & (tile_place < 249)))
        tcell = self.l2cell[to.clamp(0, 360)]; ok = ok & (tcell >= 0)
        bidc = bid.clamp(0, 47); kb = bidc % 24; ownb = bidc // 24
        accb = torch.where(ownb == 0, r[:, 48], r[:, 49]); acct = (accb >> (2 * (kb - 20).clamp(min=0))) & 3
        btype = torch.where(bk == 0, torch.zeros_like(bk),
                torch.where(bk == 1, 1 + acct, torch.where(bk == 2, torch.where(kb == 18, 5, 6), 7 + bid.clamp(0, 5))))
        bcell = torch.where(bk == 0, torch.full_like(bk, -1), self.l2cell[bl.clamp(0, 360)])
        return ok, frm, tcell.clamp(min=0), btype, bcell

    def targets(self, r, turn=None):
        """value/score targets and move targets: the move played (Champion games) or the search's visit shares (self-play)"""
        rl = r.long(); B = r.shape[0]; dev = self.dev
        result = ((rl[:, 50] >> 1) & 3) - 1
        score = (rl[:, 52] | (rl[:, 53] << 8)).to(torch.int16).float() / 100.0
        flags = rl[:, 164]; selfplay = (flags != 255) & (((flags >> 4) & 1) == 1)
        randm = (flags != 255) & ((flags & 1) == 1)
        T = {k: torch.zeros(B, n, device=dev) for k, n in (("from", NFROM), ("to", NC), ("bt", NBT), ("bc", NC))}
        wsum = torch.zeros(B, device=dev); bcw = torch.zeros(B, device=dev)
        def add(ok, frm, tc, bt, bc, w):
            nonlocal wsum, bcw
            w = w * ok.float(); ar = torch.arange(B, device=dev)
            T["from"][ar, frm.clamp(0, NFROM - 1)] += w; T["to"][ar, tc] += w; T["bt"][ar, bt] += w
            hb = bc >= 0; T["bc"][ar, bc.clamp(min=0)] += w * hb.float(); bcw = bcw + w * hb.float(); wsum = wsum + w
        # Champion games: the move played (random variety moves are skipped)
        ok, frm, tc, bt, bc = self.move_parts(r, 54)
        add(ok, frm, tc, bt, bc, ((~selfplay) & (~randm)).float())
        # self-play: up to 8 searched moves with their share of visits (int16, x10000)
        for j in range(8):
            o = 64 + 12 * j
            okj, fj, tj, btj, bcj = self.move_parts(r, o)
            share = (rl[:, o + 10] | (rl[:, o + 11] << 8)).float() / 10000.0
            add(okj, fj, tj, btj, bcj, share * selfplay.float())
        has = wsum > 1e-6
        for k in ("from", "to", "bt"): T[k] = T[k] / wsum.clamp(min=1e-6).unsqueeze(1)
        T["bc"] = T["bc"] / bcw.clamp(min=1e-6).unsqueeze(1); hasbc = bcw > 1e-6
        if turn is not None:                     # the board turned 180 degrees: squares map c -> 288 - c
            flipc = torch.arange(NC - 1, -1, -1, device=dev)
            for k in ("to", "bc"): T[k] = torch.where(turn.unsqueeze(1), T[k][:, flipc], T[k])
            ff = torch.cat([flipc, torch.arange(NC, NFROM, device=dev)])
            T["from"] = torch.where(turn.unsqueeze(1), T["from"][:, ff], T["from"])
        return result, score, ~selfplay, T, has, hasbc

# ---------------- network ----------------
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(c)
        self.line = nn.Conv2d(2 * c, c, 1, bias=False)   # row and column summaries: harmonies run along lines
        self.gpool = nn.Linear(c, c)                     # whole-board summary
    def forward(self, x, mask, cnt_r, cnt_c, cnt):
        h = F.relu(self.b1(self.c1(x))) * mask
        row = h.sum(3, keepdim=True) / cnt_r; col = h.sum(2, keepdim=True) / cnt_c
        h = (h + self.line(torch.cat([row.expand_as(h), col.expand_as(h)], 1))) * mask
        g = h.sum((2, 3)) / cnt
        h = (h + self.gpool(g).view(h.shape[0], -1, 1, 1)) * mask
        return F.relu(x + self.b2(self.c2(h))) * mask

class SkudNet(nn.Module):
    def __init__(self, nin=55, c=64, blocks=6):
        super().__init__()
        self.c, self.nblocks, self.nin = c, blocks, nin
        self.stem = nn.Conv2d(nin, c, 3, padding=1, bias=False); self.sbn = nn.BatchNorm2d(c)
        self.blocks = nn.ModuleList([Block(c) for _ in range(blocks)])
        self.vconv = nn.Conv2d(c, 32, 1); self.vfc1 = nn.Linear(64, 128); self.vfc2 = nn.Linear(128, 4)
        self.pconv = nn.Conv2d(c, 32, 1); self.pmaps = nn.Conv2d(32, 3, 1); self.pfc = nn.Linear(64, 6 + NBT)
    def forward(self, x):
        mask = x[:, 53:54]
        cnt_r = mask.sum(3, keepdim=True).clamp(min=1); cnt_c = mask.sum(2, keepdim=True).clamp(min=1); cnt = mask.sum((2, 3)).clamp(min=1)
        h = F.relu(self.sbn(self.stem(x))) * mask
        for b in self.blocks: h = b(h, mask, cnt_r, cnt_c, cnt)
        v = F.relu(self.vconv(h)) * mask
        vf = torch.cat([v.sum((2, 3)) / cnt, (v - (1 - mask) * 1e4).amax((2, 3))], 1)
        out = self.vfc2(F.relu(self.vfc1(vf)))
        p = F.relu(self.pconv(h)) * mask
        maps = self.pmaps(p).flatten(2)                          # (B, 3, 289): from square, to square, bonus square
        pf = self.pfc(torch.cat([p.sum((2, 3)) / cnt, (p - (1 - mask) * 1e4).amax((2, 3))], 1))
        m = mask.flatten(1) < .5
        frm = torch.cat([maps[:, 0].masked_fill(m, -1e4), pf[:, :6]], 1)
        return out[:, :3], out[:, 3], frm, maps[:, 1].masked_fill(m, -1e4), pf[:, 6:], maps[:, 2].masked_fill(m, -1e4)

# ---------------- export for SkudLab (WebAssembly) ----------------
RING_PLANES = 6   # extra inputs from the engine (eng_feats): harmony lines, ring coverage, ring-closing squares, mine/theirs
def add_ring(x, r, turn, feat_fn):
    """Append the ring inputs to x. r: records (k,176) uint8 on any device; feat_fn(numpy records) -> numpy (k,6,289) uint8.
    The planes come unturned from the engine and are turned here exactly like the board planes."""
    f = torch.from_numpy(feat_fn(np.ascontiguousarray(r.detach().cpu().numpy()))).to(x.device).to(x.dtype).view(-1, RING_PLANES, G, G)
    if turn is not None:
        t = turn.to(x.device)
        if bool(t.any()): f[t] = f[t].flip(2, 3)
    return torch.cat([x, f], 1)

def widen_inputs(net, extra):
    """Same network with `extra` more input planes whose weights start at zero: it plays exactly as before until training uses them."""
    new = SkudNet(net.nin + extra, net.c, net.nblocks).to(next(net.parameters()).device)
    sd = dict(net.state_dict()); w = sd["stem.weight"]
    sd["stem.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra, *w.shape[2:], device=w.device, dtype=w.dtype)], 1)
    new.load_state_dict(sd); new.train(net.training); return new

def export_skudnet(net, path):
    """batch norm folded into the convolutions; 3x3 weights as [9][cin][cout], 1x1 as [cin][cout], linear as [in][out]"""
    net = net.float().eval(); parts = []
    def fold(conv, bn):
        w = conv.weight.detach(); s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        return w * s.view(-1, 1, 1, 1), bn.bias.detach() - bn.running_mean * s
    def c3(w): return w.permute(2, 3, 1, 0).reshape(-1)            # (cout,cin,3,3) -> [ky][kx][cin][cout]
    def c1(w): return w[:, :, 0, 0].t().reshape(-1)                 # -> [cin][cout]
    def lin(l): return l.weight.detach().t().reshape(-1)
    w, b = fold(net.stem, net.sbn); parts += [c3(w), b]
    for blk in net.blocks:
        w1, b1 = fold(blk.c1, blk.b1); w2, b2 = fold(blk.c2, blk.b2)
        parts += [c3(w1), b1, c1(blk.line.weight.detach()), lin(blk.gpool), blk.gpool.bias.detach(), c3(w2), b2]
    parts += [c1(net.vconv.weight.detach()), net.vconv.bias.detach(), lin(net.vfc1), net.vfc1.bias.detach(), lin(net.vfc2), net.vfc2.bias.detach()]
    parts += [c1(net.pconv.weight.detach()), net.pconv.bias.detach(), c1(net.pmaps.weight.detach()), net.pmaps.bias.detach(), lin(net.pfc), net.pfc.bias.detach()]
    flat = torch.cat([p.reshape(-1).float().cpu() for p in parts]).numpy()
    with open(path, "wb") as f:
        f.write(b"SKUDNET3"); f.write(struct.pack("<4i", net.nin, net.c, net.nblocks, flat.size)); f.write(flat.astype("<f4").tobytes())

def save(net, path, meta):
    torch.save({"model": net.state_dict(), "nin": net.nin, "ch": net.c, "blocks": net.nblocks, "v": 3, **meta}, path + ".pt")
    export_skudnet(net, path + ".skudnet")

def load(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = SkudNet(ck["nin"], ck["ch"], ck["blocks"]).to(dev); net.load_state_dict(ck["model"]); return net, ck

# ---------------- data ----------------
def read_file(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            return np.frombuffer(bytearray(z.read(z.namelist()[0])), np.uint8)
    return np.fromfile(path, np.uint8)

def load_data(paths):
    arrs = []
    for p in paths:
        raw = read_file(p); n = raw.size // REC
        arrs.append(raw[: n * REC].reshape(n, REC)); print(f"  {os.path.basename(p)}: {n:,} positions")
    data = np.concatenate(arrs) if len(arrs) > 1 else arrs[0]
    if len(arrs) > 1:                                     # files overlap (each export holds everything so far): drop repeats
        key = np.ascontiguousarray(data[:, :64]).view(np.dtype((np.void, 64))).ravel()
        _, keep = np.unique(key, return_index=True); data = data[np.sort(keep)]
        print(f"  {len(data):,} after removing repeats")
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*"); ap.add_argument("--blocks", type=int, default=6); ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--name", default=None); ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU (slow!)")
    files = a.files or sorted(glob.glob(os.path.join(os.path.expanduser("~"), "Downloads", "skudlab-positions-*.zip")))
    if not files: sys.exit("No data files: give their names, or put skudlab-positions-*.zip in Downloads.")
    print("data:"); data = load_data(files); n = len(data)
    gid = np.ascontiguousarray(data[:, 160:164]).view(np.uint32).ravel()
    h = (gid.astype(np.uint64) * 2654435761) & 0xffffffff
    hold = ((h >> 27) == 7) & (gid != 0xffffffff)
    if hold.sum() < min(1000, n // 50):
        blk = max(1, min(2000, n // 40)); hold = (np.arange(n) // blk) % 20 == 7
    tr_idx = np.nonzero(~hold)[0]; va_idx = np.nonzero(hold)[0]
    if len(va_idx) > 60000: va_idx = np.random.default_rng(1).choice(va_idx, 60000, replace=False)
    sp = int(((data[:, 164] != 255) & (((data[:, 164] >> 4) & 1) == 1)).sum())
    print(f"  training on {len(tr_idx):,}, checking on {len(va_idx):,} from games never trained on ({sp:,} self-play positions)")

    dec = Decoder(dev)
    if a.start:
        net, ck = load(a.start, dev); print(f"starting from {a.start}")
    else:
        net = SkudNet(dec.NIN, a.ch, a.blocks).to(dev)
    name = a.name or f"skudnet_{net.nblocks}x{net.c}"
    print(f"network: {net.nblocks} blocks x {net.c} channels, {sum(p.numel() for p in net.parameters())/1e6:.2f}M weights -> {name}.pt / {name}.skudnet")
    data_g = torch.from_numpy(np.ascontiguousarray(data)).to(dev); del data
    tr_g = torch.from_numpy(tr_idx).to(dev); va_t = data_g[torch.from_numpy(va_idx).to(dev)]
    torch.backends.cudnn.benchmark = True; use_amp = dev == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per = len(tr_idx) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per, pct_start=0.05)

    def soft_ce(logits, target, has):
        l = -(target * F.log_softmax(logits.float(), 1)).sum(1)
        return (l * has.float()).sum() / has.float().sum().clamp(min=1)

    def evaluate():
        net.eval(); ok = cnt = sok = mok = mcnt = 0; vloss = 0.0; nb = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(va_t), 2048):
                r = va_t[i:i + 2048]; x = dec.inputs(r)
                res, score, champ, T, has, hasbc = dec.targets(r)
                lv, sv, fr, to, bt, bc = net(x)
                vloss += F.cross_entropy(lv.float(), res + 1).item(); nb += 1
                d = res != 0; p = lv.float().softmax(1)
                ok += (((p[:, 2] > p[:, 0]) == (res > 0)) & d).sum().item(); cnt += d.sum().item()
                sok += (((score > 0) == (res > 0)) & d & (score != 0) & champ).sum().item()
                # move match: the top-scoring choice of each part matches the chosen move
                okm, f0, t0_, b0, c0 = dec.move_parts(r, 54)
                hit = (fr.argmax(1) == f0) & (to.argmax(1) == t0_) & (bt.argmax(1) == b0) & ((b0 == 0) | (bc.argmax(1) == c0))
                mok += (hit & okm & has).sum().item(); mcnt += (okm & has).sum().item()
        net.train()
        return vloss / max(1, nb), ok / max(1, cnt), sok / max(1, cnt), mok / max(1, mcnt)

    log = open(name + "_log.csv", "a"); log.write("time,pass,result_loss,picks_winner,search_picks_winner,move_match\n")
    best = 1e9; since = 0; step = 0; t0 = time.time(); check_every = max(50, steps_per // 8)
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    try:
        for ep in range(a.epochs):
            perm = tr_g[torch.randperm(len(tr_g), device=dev, generator=gen)]
            for i in range(0, len(perm) - a.batch + 1, a.batch):
                r = data_g[perm[i:i + a.batch]]; turn = torch.rand(a.batch, device=dev, generator=gen) < 0.5
                x = dec.inputs(r, turn); res, score, champ, T, has, hasbc = dec.targets(r, turn)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    lv, sv, fr, to, bt, bc = net(x)
                lres = F.cross_entropy(lv.float(), res + 1)
                lsc = (F.mse_loss(sv.float(), torch.tanh(score / 20.0), reduction="none") * champ.float()).sum() / champ.float().sum().clamp(min=1)
                lpol = soft_ce(fr, T["from"], has) + soft_ce(to, T["to"], has) + soft_ce(bt, T["bt"], has) + 0.5 * soft_ce(bc, T["bc"], hasbc)
                loss = 0.7 * lres + 1.0 * lsc + 0.25 * lpol
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step(); sched.step(); step += 1
                if step % check_every == 0:
                    vl, acc, sacc, macc = evaluate(); at = step / steps_per; mark = ""
                    if vl < best - 1e-4:
                        best = vl; since = 0; mark = "  <- best so far, saved"; save(net, name, {"acc": acc, "move": macc, "at": at})
                    else: since += 1
                    el = time.time() - t0
                    print(f"pass {at:5.2f} | picks winner {acc*100:5.1f}% (search {sacc*100:4.1f}%) | move match {macc*100:5.1f}% | "
                          f"loss {vl:.4f} | {el/60:5.1f} min | {step*a.batch/el:,.0f} pos/s{mark}", flush=True)
                    log.write(f"{el:.0f},{at:.2f},{vl:.5f},{acc:.4f},{sacc:.4f},{macc:.4f}\n"); log.flush()
                    if since >= 8: print(f"No improvement for a while: stopping. Best version: {name}.pt and {name}.skudnet"); return
    except KeyboardInterrupt:
        print(f"\nStopped. Best version: {name}.pt and {name}.skudnet")
    print(f"Done. Best version: {name}.pt and {name}.skudnet")

if __name__ == "__main__":
    main()
