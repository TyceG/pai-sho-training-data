SkudZero vs your bot - match kit

SkudZero gen 36 (skudzero_gen0036.pt): a 6x64 AlphaZero-style network (about 560,000 weights) plus our C++ search.
Your engine is the referee: every move goes through your rules, and both bots get the same number of searches.
Games come in pairs with the same opening flower and the same two random opening moves, sides swapped.

Needs: Python 3.10+ with numpy and PyTorch (CPU is fine), Node.js, and Windows (spengine.dll) or Linux (libspengine.so).

Run, from this folder:
  python match_friend.py skudzero_gen0036.pt --games 20 --visits 400 --his-static PATH\TO\testskudpaisho\static --his-net n1.bin

  --visits      searches per move for both bots
  --his-static  your site's static folder (the one with ai/ai-relaxed.wasm and ai/nets/)
  --his-net     which of your networks to use (file name in ai/nets/)
  --games       number of games (pairs: keep it even)

Files:
  match_friend.py    runs the match and prints each game and the total
  referee.js         wraps your ai-relaxed.wasm as referee and player (one JSON request per line)
  skudzero.py, train_net.py, spengine.dll / libspengine.so   SkudZero's search, network code and engine
