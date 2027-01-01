# Pai Sho training data

Training data and networks for Skud Pai Sho bots, shared so everyone's bots can get stronger.

## SkudZero self-play data, generations 0–37

**Download:** [skudzero_data_gen0-37.zip](https://github.com/TyceG/pai-sho-training-data/releases/download/skudzero-gen0-37/skudzero_data_gen0-37.zip) (220 MB zipped, 650 MB unzipped), also on the [Releases page](https://github.com/TyceG/pai-sho-training-data/releases).

About 3.7 million positions from SkudZero's self-play. One position per 176-byte record in `.bin` files.
These are SkudZero's own games, not games between rule-based bots.

Every position has:
- where all 48 tiles are, the accent tiles each player picked, whose turn it is and the turn number
- the game's result from the view of the player to move, and how the game ended (Harmony Ring, harmonies after the last basic flower, or a draw)
- SkudZero's search: the 8 moves it visited most, with their share of its 600 searches (good targets for a network's move predictions)
- which network generation played it. Positions from games against our rule-based engine ("the Champion") are marked (byte 173 = 1); only SkudZero's moves are recorded in those.

| File | What it is |
|---|---|
| [FORMAT.md](FORMAT.md) | what every byte of a record means |
| [skud_data_reader.py](skud_data_reader.py) | Python reader (numpy only): tiles, moves and results in readable form |
| [skudzero_kit/](skudzero_kit) | SkudZero's best network (gen 36) and a match kit to play it against your own bot; see its README |

### Quick start

1. Download the zip from Releases and unzip it into a folder called `data`.
2. `python skud_data_reader.py data` prints how many positions there are and decodes the first one.
3. In your own code:
   ```python
   import skud_data_reader as R
   recs = R.load("data")      # numpy array, one row of 176 bytes per position
   d = R.decode(recs[0])      # dict: tiles, to_move, result, searched_moves with visit shares, ...
   ```

## About SkudZero

AlphaZero-style: a 6x64 residual network with PUCT search, trained on its own games plus some games against a
rule-based engine. Rules: The Garden Gate Skud Pai Sho, Guest moves first, 4 accent tiles each.
You can play it at https://tyceg.github.io/Skud-Pai-Sho/
