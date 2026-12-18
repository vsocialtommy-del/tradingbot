"""Fendi signal mode for the CLAUDE DEMO slot (18 Dec 2026, Tommy).

Reads Fendi's paid Telegram group as Tommy's own account (personal use on his
own demo only, nothing is passed on), and trades his non-risky signals:
0.01 at the top of his zone and the rest 20% in after he posts (one visit
only: if price leaves his zone first, the 20% order is cancelled), out on an M5 candle that
opens and closes past his SL (broker SL 10 pts further out as a backup if the
bot stops), TP at his TP1 (or 4 pts past the zone edge when TP is open), SL to break even at his
first follow-up message if the trade is in profit, closed on "risk hit".
"""
