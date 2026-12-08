# Research direction

- Question (one sentence): At a fixed number of unique tokens, which depth gives the lowest loss, and does that depth shrink with fewer unique tokens?
- One-sentence result: at width 64 and 1M tokens seen, 3 to 6 layers are best on text seen 1 to 4 times and 1 layer at 8 and 16 epochs, and at 8-16 epochs removing layers beats shrinking the width; with runs too short for depth to help on fresh text (width 32, 128 steps), 1 layer is best at every epoch count.
- Findings (numbers from runs/summary.json; 322 reused runs plus 51 new; every depth at its own best learning rate):
  - Width 64, 488 steps: best depth 3.6 layers at 1 epoch (1M unique tokens), 6 (edge) at 4 epochs, 1 (edge) at 8 and 16 epochs. Loss change per doubling of layers -0.035, -0.046, +0.050, +0.141 at 1, 4, 8, 16 epochs. 6 layers minus 1 layer: -0.088, -0.124, +0.121, +0.366.
  - Removing layers against shrinking the width: at 16 and 8 epochs the 1-layer width-64 model beats the best 3-layer model of widths 16-192 by 0.062 and 0.031. At equal total parameters the 1-layer lead over 3 layers is 0.004, 0.016, 0.037, 0.157 (1, 4, 8, 16 epochs); at equal block parameters 0.085, 0.078, 0.033, 0.099.
  - Width 32, 128 steps: 1 layer best or within 0.003 at 1, 4, 8, 16 epochs; on fresh text 12 layers lose 0.39. Slope over 1-4 layers 0.056, 0.014, 0.001, 0.040.
  - Rules, mean regret at width 64 (4 levels): repeated-token cost law of arXiv 2610.05591 0.014; 20 unique tokens per parameter and always 1 layer 0.058; effective-data shrink (Muennighoff et al. 2023) 0.067; fresh-data depth (Kaplan et al. 2020) 0.092; deep and thin (Liu et al. 2024) 0.127.
- Who it is for (one sentence): anyone training a small model on a small fixed corpus who must choose the depth before training.
- What is not shown yet: a 2-epoch row at width 64, 1-layer models at widths other than 64, deeper models on repeated text at width 32, longer runs at width 32, weight decay, 1/depth residual scaling, an Adam-only comparison, sizes above 0.5M parameters, GPU runs.
