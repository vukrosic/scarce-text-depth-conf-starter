<!-- starter-top:start -->
# When Text Repeats Often, Fewer Layers Win

**Paper starter** · Training data: repeated text, tokens per parameter · no GPU needed · reproduce check: 5 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_best_depth.png)

**Question:** At a fixed number of unique tokens, which depth gives the lowest loss, and does that depth shrink with fewer unique tokens?

**Result:** At width 64 and 1M tokens seen, 3 to 6 layers are best on text seen 1 to 4 times and 1 layer at 8 and 16 epochs, and at 8-16 epochs removing layers beats shrinking the width; with runs too short for depth to help on fresh text (width 32, 128 steps), 1 layer is best at every epoch count.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/scarce-text-depth-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/scarce-text-depth-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/scarce-text-depth-conf-starter
cd scarce-text-depth-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day on a CPU. All commands run from the pack root; add `--data data/fineweb_v1024 --seq 128 --batch 16 --steps 488 --eval_tokens 65536 --heads <d/16, at least 1>` to every train.py call unless stated.

**Fill 2 epochs at width 64.** Only the 3-layer model has a 500k-unique-token row at 488 steps. Run 1, 2 and 6 layers at unique tokens 499712, 4 learning rates each from 0.002 to 0.016. The claim predicts a best depth of 3 or more; a best depth of 1 at 2 epochs would move the switch point below 4 epochs.
   `python3 testbed/train.py --d 64 --layers 6 --unique_tokens 499712 --lr 0.004 --tag A_L6_U500k`

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "When Text Repeats Often, Fewer Layers Win".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

Result: at width 64 and 1M tokens seen, with every depth at its own best learning rate, 3 to 6 layers are best on text seen 1 to 4 times and 1 layer is best at 8 and 16 epochs, where 6 layers lose 0.12 and 0.37 to 1 layer. At 8 and 16 epochs the 1-layer model also beats a 3-layer model of every width from 16 to 192, so removing layers helps more than shrinking the width. The published repeated-token cost law (arXiv 2610.05591), applied to each depth, picks a depth within 0.014 loss of the best on average. With runs too short for depth to help on fresh text (width 32, 128 steps), 1 layer is best or tied at every epoch count.

What a one-GPU reader can use: before training on a small fixed corpus, compute the epoch count; from about 8 epochs on, drop layers before shrinking the width, and score candidate depths with the repeated-token cost term added to their fresh-data loss.

Closest paper: Muennighoff et al. 2023 (arXiv 2305.16264), data-constrained scaling laws; it prices repeated tokens and excess parameters but gives no depth rule.

## What is inside

| Folder or file | What it is |
|---|---|
| PAPER.pdf | The paper draft, two-column ICML preprint; arXiv source in paper-conf |
| runs | 322 reused rows (index rows) and 51 new rows at width 32, the summary with every table number, the lane script and grids used on the server |
| analysis | Collection of the reused rows, best depth per setting, the fixed-parameter comparison, rule scores, figures, grid runner |
| figs | Figure 1 (loss against depth in both settings; loss change per doubling of layers against epochs) and Figure 2 (1, 2 and 6 layers against the 3-layer width sweep) |
| testbed | The model and training code every run came from (RMSNorm, rotary positions, QK-norm, SwiGLU, Muon on block matrices, Adam elsewhere) |
| baselines | Five published rules for depth or size under repeated text and how each is scored |
| direction | Question, result, literature with verdict, open questions |
| reproduce script and run grid | Refit every number from the run rows (a few seconds, no training); with TRAIN=1 also rerun 5 short width-32 runs |

## Reproduce

Run ./reproduce.sh from this folder. Expected output: the six rule scores (cost law mean regret 0.0071 over both settings) and the width-32 table with 1 layer best at 66k, 16k and 4.1k unique tokens; both figures are rewritten. The optional training rerun needs the FineWeb-Edu token files (see data/README.md); it was not rerun on a laptop for this pack.

## Build the paper

Run the build script in the paper folder with this folder as its argument; it writes PAPER.pdf and the arXiv source package.

## Source of the runs

322 runs come from earlier small-scale studies on the same model, code and data (width 64 with 1, 2, 3 and 6 layers, and the 3-layer width sweep). 51 new runs at width 32 with 1 to 12 layers were trained on a 4-core CPU server. Scale: small scale, CPU only, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
