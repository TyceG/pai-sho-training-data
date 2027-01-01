"""SkudZero vs your friend's bot. His engine (run through node) is the referee; both bots get the same number of searches.
Games come in pairs: same opening flower and the same two random opening moves, with the sides swapped.

  python match_friend.py our_net.pt --games 20 --visits 400
"""
import argparse, ctypes, json, os, random, subprocess, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import skudzero as Z, train_net as T

class Referee:
    def __init__(self, script, net, static=None):
        self.p = subprocess.Popen(["node", script, net] + ([static] if static else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def ask(self, **m):
        self.p.stdin.write(json.dumps(m) + "\n"); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        if not r.get("ok"): raise RuntimeError(f"referee: {r.get('error')} (asked {m})")
        return r
    def play_turn(self, turn):   # a full turn "main | bonus" -> his separate actions
        parts = [t.strip() for t in turn.split("|")]; r = self.ask(cmd="play", desc=parts[0])
        if r["phase"] == "bonus":
            if len(parts) < 2: raise RuntimeError(f"his engine wants a bonus after {turn}")
            r = self.ask(cmd="play", desc=parts[1])
        elif len(parts) > 1: raise RuntimeError(f"his engine allows no bonus after {turn}")
        return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("--games", type=int, default=20); ap.add_argument("--visits", type=int, default=400)
    ap.add_argument("--his-net", default="n1.bin"); ap.add_argument("--referee", default=os.path.join(HERE, "referee.js")); ap.add_argument("--his-static", default=None, help="your site's static folder (default: ./static next to referee.js)"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--random-moves", type=int, default=2); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eng = Z.Engine(); L = eng.lib
    L.eng_ext_start.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]; L.eng_ext_think.argtypes = [ctypes.c_int] * 3
    L.eng_ext_chosen.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]; L.eng_ext_chosen.restype = ctypes.c_int
    L.eng_ext_play.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]; L.eng_ext_play.restype = ctypes.c_int
    L.eng_ext_turns.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]; L.eng_ext_turns.restype = ctypes.c_int
    L.eng_config(a.visits, 0, 100, 0, 1.5, 0.2, 8, a.threads, 0.0)
    net, _ = T.load(a.net, dev); nets = Z.Nets(dev); nets.set(0, net)
    G = Z.Group(eng, nets, 2, 1, 8); ref = Referee(a.referee, a.his_net, a.his_static); buf = ctypes.create_string_buffer(1 << 20)
    rng = random.Random(a.seed); res = {"w": 0, "l": 0, "d": 0}; how = {}; t0 = time.time()
    print(f"SkudZero ({os.path.basename(a.net)}) vs friend's bot ({a.his_net}), {a.visits} searches per decision each", flush=True)
    for k in range(a.games):
        if k % 2 == 0: pair_seed = rng.getrandbits(31); op = rng.randrange(6)
        ours = k % 2                      # 0 = we are Host, 1 = we are Guest (Guest moves first)
        pr = random.Random(pair_seed); r = ref.ask(cmd="new", op=op); L.eng_ext_start(2, 0, op, pair_seed)
        moves = 0; ours_t = his_t = 0.0
        for _ in range(a.random_moves):  # the same random opening moves for both games of a pair
            n = L.eng_ext_turns(2, 0, buf, len(buf)); turns = buf.value.decode().strip().split("\n"); t = pr.choice(turns)
            r = ref.play_turn(t); assert L.eng_ext_play(2, 0, t.encode()) == 1; moves += 1
        while r["phase"] != "over":
            if r["toMove"] == ours:
                s = time.time(); L.eng_ext_think(2, 0, a.visits)
                while L.eng_ext_chosen(2, 0, buf, len(buf)) == 0: G.step()
                t = buf.value.decode(); ours_t += time.time() - s; r = ref.play_turn(t)
            else:
                s = time.time(); m1 = ref.ask(cmd="think", visits=a.visits, seed=rng.getrandbits(30))["desc"]; r = ref.ask(cmd="play", desc=m1); t = m1
                if r["phase"] == "bonus":
                    m2 = ref.ask(cmd="think", visits=a.visits, seed=rng.getrandbits(30))["desc"]; r = ref.ask(cmd="play", desc=m2); t = m1 + " | " + m2
                his_t += time.time() - s
            if L.eng_ext_play(2, 0, t.encode()) != 1: raise RuntimeError(f"our engine refused {t}")
            moves += 1
        w = r["winner"]; why = {1: "ring", 2: "last flower planted", 3: "both passed", 4: "turn limit"}.get(r["reason"], str(r["reason"]))
        tag = "draw" if w is None or w < 0 else ("SkudZero" if w == ours else "friend")
        res["d" if tag == "draw" else ("w" if tag == "SkudZero" else "l")] += 1; how[why] = how.get(why, 0) + 1
        print(f"game {k+1:2d}: opening {['R3','R4','R5','W3','W4','W5'][op]}, SkudZero as {'Guest' if ours else 'Host'} -> {tag:8s} ({why}, {moves} moves, midlines {r['mid'][0]}-{r['mid'][1]})"
              f"  | SkudZero {res['w']}-{res['l']}-{res['d']}  | think time ours {ours_t:.0f}s his {his_t:.0f}s  ({(time.time()-t0)/60:.0f} min)", flush=True)
    n = sum(res.values()); sc = (res["w"] + 0.5 * res["d"]) / max(1, n)
    print(f"\nRESULT: SkudZero {res['w']} wins, {res['l']} losses, {res['d']} draws -> {sc*100:.0f}%  ({Z.elo(sc):+.0f} Elo)  endings: {how}", flush=True)

if __name__ == "__main__":
    main()
