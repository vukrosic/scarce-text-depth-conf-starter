# Closest published work

Closest paper: Muennighoff et al. 2023 (arXiv 2305.16264, Scaling Data-Constrained Language Models): with repeated text, smaller models trained for more epochs beat Chinchilla-sized ones; the rule is about total size, not depth.

Also close: van Biljon, Pretorius and Kreutzer 2020 (arXiv 2004.04418, On Optimal Transformer Depth for Low-Resource Language Translation): encoder-decoder translation on small corpora works best at low-to-moderate depth, at a fixed corpus per language, depth adds parameters, no learning-rate retune per depth. Kaplan et al. 2020 (arXiv 2001.08361): on fresh data loss depends weakly on depth versus width. Xue et al. 2023 (arXiv 2305.13230, To Repeat or Not To Repeat): larger models overfit repeated tokens sooner; dropout helps; no depth sweep. Lovelace et al. 2026 (arXiv 2605.01640): overfitting penalty in the data-constrained loss law. Dey et al. 2025 (CompleteP, arXiv 2505.01618): depth-scaled residual branches widen the good shapes on fresh data.

Verdict: partly known. The direction "smaller models when text repeats" is known (Muennighoff et al. 2023); "shallow translation models on small corpora" is known for one task (van Biljon et al. 2020). Not found: the best depth of a decoder language model measured against the number of unique tokens at a fixed step budget, every depth at its own tuned learning rate, and the same comparison at a fixed parameter count.

Gap this starter takes: best depth (each depth at its best learning rate) against unique tokens at a fixed number of training steps, in two settings (width 64, 1-6 layers; width 32, 1-12 layers), plus a fixed-parameter control that trades depth for width.
