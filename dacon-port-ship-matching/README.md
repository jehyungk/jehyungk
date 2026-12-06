# Ship Name Matching — Port AI Contest (Dacon, 2026)

Ships come to a port. People write each ship's name by hand. Sometimes they spell it wrong.
Sometimes they write a short name or an old name. Then one ship looks like many ships.
This AI finds the real ship. It is right 92 times out of 100.

**Accuracy: 92.2%** on the public leaderboard (score 0.9223, final submission).

![Contest leaderboard: our team's score 0.9223](leaderboard.png)

## In plain words (for non-engineers)

Korean ports keep a log of every ship that comes in and goes out.
Staff type the ship names by hand, so the same ship shows up in many forms:

| What was typed | What it really is |
|---|---|
| a Korean spelling of an English name | the English name in the official list |
| a typo, a missing space, a short form | the full, correct name |
| "… 3" vs "… III" | the same sister ship number |
| an old name | the ship's new name |

The official list has about **78,600 ships**.
For each log entry, the program has to point to the one right ship.
It got **92 out of 100** right on the contest's hidden test set.

Why it matters: when every record points to the right ship, a port can count traffic, check safety history
and plan berths without people fixing names by hand.

### How I worked

This was a team entry.
I worked as an **AI workflow builder**: I split the problem into small steps,
directed AI coding agents (Claude) to build and test each idea, kept a written log of every submission,
and chose which version to submit.
An idea was kept only if it raised the score in a fair check; ideas that did not help were dropped.

## How it works (for engineers)

Each record is routed by the alphabet of its ship name:

| Path | Folder | Approach |
|---|---|---|
| Korean (Hangul) names | `model/kr/` | Rule-based transliteration of catalog names into Hangul (`translit.py`), a sound model that scores how a Korean spelling was heard from an English name (`chan.py`), extra candidate branches inside a gross-tonnage window (`br2.py`, `kr7.py`), and gates that only replace the base answer when the score gap is large enough (`gate_cd.py`, `kr2.json`) |
| English (Latin) names | `model/en/` | Candidates from spelling score, shared words, abbreviation pairs and character makeup; then 59 features and an average of 3 LightGBM rankers that differ only by seed (`en_rank6_s*.txt`) |

Building blocks:
- **Sound model** (`chan.py`): learns how English letters turn into Korean sounds, including letter-name abbreviations.
- **Trailing numbers** (`tailnum.py`): tells sister ships apart ("… I / II / III", "3호", "Two").
- **Word features** (`wordx.py`): robust to abbreviations, dropped words, initials and word order.
- **Rename rescue** (`rename_rescue.py`): finds ships whose name changed, not just misspelled.
- Tonnage, flag and ship-type agreement as extra signals.

`script.py` runs both paths and writes `output/submission.csv`.
Every record is solved on its own (no answer depends on other test rows).
Only `numpy`, `lightgbm` and the Python standard library are used; no internet, no pickle files.

## Folder layout

```
script.py               entry point: reads data/, writes output/submission.csv
requirements.txt
model/
  merge_manifest.json   sha256 of every file in the merged package
  en/                   English-name path (matcher, features, 3 LightGBM models)
  kr/                   Korean-name path (its own script.py + model/)
```

## What is not included

The contest rules do not allow sharing the competition data outside the contest.
So this folder leaves out:
- `data/` (train, test, vessel catalog)
- both `params.json` files — lookup tables built from the training data

Because of that, the code does not run as-is. It is shared to show the method and the engineering.

## Credits

The English-name path (`model/en/`) and the design of its v6 ranker come from my teammate,
shared here with their permission. The Korean-name path, the merge of the two paths,
and the final submission choice are my part.
