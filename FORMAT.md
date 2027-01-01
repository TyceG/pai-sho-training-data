# SkudZero self-play data

Positions from SkudZero, an AlphaZero-style Skud Pai Sho bot: self-play games (a 6x64 residual network with PUCT
search, 600 searches per recorded move), plus games against a rule-based engine ("the Champion", 3-move-deep search).
Shared so both bots can improve. `skud_data_reader.py` decodes everything below (numpy only).

Each `.bin` file is a plain list of **176-byte records**, one position per record. Little-endian.

| Bytes | Meaning |
|---|---|
| 0-47 | Where each of the 48 tiles is. Tile `i`: owner `i // 24` (0 Host, 1 Guest); `k = i % 24`: 0-17 basic flowers, type `k // 3` (0 Rose R3, 1 Chrysanthemum R4, 2 Rhododendron R5, 3 Jasmine W3, 4 Lily W4, 5 White Jade W5); 18 White Lotus; 19 Orchid; 20-23 accent tiles. Value: 0-248 = board point (see below), 250 = not played yet, 251 = off the board |
| 48, 49 | Accent types for Host, Guest: 2 bits per accent tile (tile 20+j uses bits 2j..2j+1): 0 Rock, 1 Wheel, 2 Knotweed, 3 Boat |
| 50 | bit 0: player to move (0 Host, 1 Guest). bits 1-2: game result + 1, from the view of the player to move (0 loss, 1 draw, 2 win) |
| 51 | ply (turn number) |
| 52-53 | int16, score target x100 |
| 54-63 | the move played (10-byte move, below). Used for Champion-game positions |
| 64-159 | the 8 moves the search visited most: each 12 bytes = 10-byte move + uint16 share of the search's visits x10000 (shares of all visits, so they add up to 1 or a bit less). Filled for every SkudZero move, including its moves in Champion games |
| 160-163 | game id |
| 164 | flags: bit 4 = self-play record (visit shares valid), bit 0 = random variety move; 255 = none |
| 165 | how the game ended: 0 Harmony Ring, 1 harmonies after the last basic flower, 2 draw by move limit, 3 other draw |
| 166 | game length in plies |
| 170-171 | generation of the network that played it |
| 172 | which computer played it |
| 173 | 1 = game against the Champion (only SkudZero's moves are recorded) |

**Board points**: go through `l = 0..360`, `x = l % 19 - 9`, `y = l // 19 - 9`, keep the point if `|y| <= 8` and
`|x| <= (8 if |y| <= 4 else 12 - |y|)`. The n-th kept point is board point n (249 points, gates included). (0, 0) is the centre.

**10-byte move**: byte 0: 255 = no move; bit 0 = planting from the reserve (1) or moving a tile on the board (0);
bits 1-2 = harmony bonus: 0 none, 1 accent tile, 2 White Lotus / Orchid, 3 basic flower planted.
Byte 1: the tile moved (tile number as above), or the flower type planted (0-5).
Bytes 2-3: int16 destination, bytes 4-5: int16 bonus tile (tile number; flower type for bonus 3),
bytes 6-7: int16 bonus location. Locations here use the 19x19 index `l = (y + 9) * 19 + (x + 9)`. Bytes 8-9: reserved.

Positions are stored from the engine's point of view; the board is not turned for the player to move.
Rules: the Garden Gate (TGG) Skud Pai Sho rules, Guest moves first, 4 accent tiles each.
