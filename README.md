# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-6c5ce7)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun forecasting](https://img.shields.io/badge/make.fun-forecasting-00b894)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun ai-agents](https://img.shields.io/badge/make.fun-ai--agents-0984e3)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads one snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 game ids to `/output/<id>.out`: the games under 25,000 visits
likeliest to pass 100,000 visits within 30 days.

Approach: a ridge regression fitted on the 12 public practice snapshots
predicts each game's log visits over the next 30 days from robust features
of its 14-day series (recent level, shrunk Theil–Sen slope, recent growth,
spike/fade indicators), its age, favorites and session length (staying
power), and the platform drift estimated from established games. Breakout
probability is the normal tail probability of reaching the needed visits.
The list length maximises the expected chance of clearing the score bars,
averaging over week kinds (nothing / quiet / normal / viral) weighted by
how well the platform drift matches each kind — so a week where nothing
broke out is answered with an empty list and a viral week with ten picks.

Leave-one-snapshot-out on the practice set: mean score 0.74, all 12
practice snapshots at or above the 0.4 bar, and the brief's example exact.
