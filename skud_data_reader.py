"""Reader for SkudZero self-play data (Skud Pai Sho). Needs only numpy.

    python skud_data_reader.py path/to/data          # summary + first position, decoded
    import skud_data_reader as R; recs = R.load("data"); R.decode(recs[0])

Every .bin file is a plain list of 176-byte records, one position each. See FORMAT.md.
"""
import glob, os, sys
import numpy as np

REC = 176
FLOWERS = ["Rose (Red 3)", "Chrysanthemum (Red 4)", "Rhododendron (Red 5)", "Jasmine (White 3)", "Lily (White 4)", "White Jade (White 5)"]
ACCENTS = ["Rock", "Wheel", "Knotweed", "Boat"]
PLAYERS = ["Host", "Guest"]
ENDS = ["won by a Harmony Ring", "won on harmonies after the last basic flower", "draw (move limit)", "draw"]

def _points():
    pts = []
    for l in range(361):
        x, y = l % 19 - 9, l // 19 - 9
        w = 8 if abs(y) <= 4 else 12 - abs(y)
        if abs(y) <= 8 and abs(x) <= w: pts.append((x, y))
    return pts
POINTS = _points()                      # the 249 board points, index -> (x, y); (0, 0) is the centre
def xy_of_index(l): return (l % 19 - 9, l // 19 - 9)   # moves use a 19x19 index: l = (y + 9) * 19 + (x + 9)

def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.bin"))) if os.path.isdir(path) else [path]
    parts = []
    for f in files:
        b = np.fromfile(f, np.uint8); b = b[: len(b) // REC * REC]   # ignore a cut-off record at the end (a file copied while being written)
        parts.append(b.reshape(-1, REC))
    return np.concatenate(parts) if parts else np.zeros((0, REC), np.uint8)

def tile_name(i, r):
    own, k = i // 24, i % 24
    if k < 18: name = FLOWERS[k // 3]
    elif k == 18: name = "White Lotus"
    elif k == 19: name = "Orchid"
    else: name = ACCENTS[(r[48 + own] >> (2 * (k - 20))) & 3]
    return PLAYERS[own], name

def _i16(r, c):
    v = int(r[c]) | (int(r[c + 1]) << 8); return v - 65536 if v >= 32768 else v

def decode_move(r, o):
    """10 bytes at o -> dict, or None if empty"""
    r = [int(v) for v in r]
    b0 = int(r[o])
    if b0 == 255: return None
    plant, bonus = b0 & 1, (b0 >> 1) & 3
    mid, to, bid, bl = int(r[o + 1]), _i16(r, o + 2), _i16(r, o + 4), _i16(r, o + 6)
    m = {"to": xy_of_index(to)}
    if plant: m["plant"] = FLOWERS[mid] if mid < 6 else mid
    else: m["move_tile"] = tile_name(mid, r); m["from"] = POINTS[r[mid]] if r[mid] < 249 else None
    if bonus == 1: m["bonus"] = ("accent", tile_name(bid, r)[1], xy_of_index(bl))
    elif bonus == 2: m["bonus"] = ("White Lotus" if bid % 24 == 18 else "Orchid", xy_of_index(bl))
    elif bonus == 3: m["bonus"] = ("plant", FLOWERS[bid] if 0 <= bid < 6 else bid, xy_of_index(bl))
    return m

def decode(r):
    r = [int(v) for v in r]
    stm = r[50] & 1; res = ((r[50] >> 1) & 3) - 1
    tiles = []
    for i in range(48):
        p = int(r[i]); own, name = tile_name(i, r)
        tiles.append({"owner": own, "tile": name, "where": POINTS[p] if p < 249 else ("not played yet" if p == 250 else "off the board")})
    flags = int(r[164]); selfplay = flags != 255 and (flags >> 4) & 1
    d = {"to_move": PLAYERS[stm], "result_for_player_to_move": {1: "win", 0: "draw", -1: "loss"}[res],
         "game_ended": ENDS[r[165]] if r[165] < 4 else "?", "game_length_plies": int(r[166]), "ply": int(r[51]),
         "score_target": _i16(r, 52) / 100.0, "vs_champion_game": bool(r[173] == 1), "generation": int(r[170]) + 256 * int(r[171]),
         "tiles": tiles}
    if selfplay:
        d["searched_moves"] = [dict(decode_move(r, 64 + 12 * j), visit_share=(int(r[74 + 12 * j]) | (int(r[75 + 12 * j]) << 8)) / 10000.0)
                               for j in range(8) if decode_move(r, 64 + 12 * j)]
    else:
        d["move_played"] = decode_move(r, 54); d["random_variety_move"] = bool(flags != 255 and flags & 1)
    return d

if __name__ == "__main__":
    recs = load(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(f"{len(recs):,} positions")
    if len(recs):
        import pprint; d = decode(recs[0]); d["tiles"] = [t for t in d["tiles"] if isinstance(t["where"], tuple)]; pprint.pprint(d, width=120)
