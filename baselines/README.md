# Baselines: five published ways to pick the depth when text is scarce

The test: for every number of unique tokens, each rule predicts a number of layers. The score is the regret, the loss at the predicted depth minus the lowest loss at that number of unique tokens, each depth at its own best learning rate. A prediction between two tested depths is read off a straight line in log depth; a prediction outside the tested depths is clipped to the nearest one. Numbers come from runs/summary.json (rules), written by the depth analysis script.

| # | Rule | Source | What it predicts here | How it is scored |
|---|---|---|---|---|
| 1 | Shape barely matters; pick the fresh-data best depth | Kaplan et al. 2020 (arXiv:2001.08361) | the same depth at every number of unique tokens | the best depth on single-epoch text at the same step budget (vertex of a parabola in log depth) |
| 2 | Data-constrained scaling: repeated tokens are worth less | Muennighoff et al. 2023 (arXiv:2305.16264) | the fresh-data best depth, shrunk by the effective-data ratio D'/D = (1 + R*(1 - exp(-(R - 1)/R*)))/R with R* = 15.4 | depth scaled by the ratio; the paper gives a size rule, not a depth rule, so this is our reading |
| 3 | Repeated-token cost: extra loss 0.0203 z^1.07 bits per byte, z = (R - 1) N / U | What Is a Repeated Token Worth? 2026 (arXiv:2610.05591) | each depth's fresh-data loss plus the cost term with N its block parameters; the depth with the lowest sum | published coefficient, no refit; fresh-data loss measured at the same step budget |
| 4 | Deep and thin is best for small models | Liu et al. 2024, MobileLLM (arXiv:2402.14905) | the deepest tested depth | deepest depth at every level |
| 5 | Compute-optimal 20 tokens per parameter, applied to unique tokens | Hoffmann et al. 2022 (arXiv:2203.15556) | block parameters = unique tokens / 20, at fixed width | depth = U / 20 divided by the block parameters per layer |

Plain extra row: the shallowest tested depth (1 layer) at every level.

Measured scores are in Table 3 of the paper.
