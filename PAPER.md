# When Text Repeats Often, Fewer Layers Win

## Abstract

With limited training text, a fixed step budget reads it several times. At width 64 and 1M tokens seen, with every depth at its own best learning rate (322 reused runs), 3 to 6 layers are best on text seen once or 4 times and 1 layer at 8 and 16 epochs; at 16 epochs 6 layers lose 0.37 loss to 1 layer. There the 1-layer model also beats a 3-layer model of every tested width, so removing layers helps more than shrinking the width. Muennighoff et al. (2023) price repeated tokens but give no depth rule; the published repeated-token cost law of arXiv 2610.05591, applied per depth, picks a depth within 0.014 loss of the best on average. At width 32 with only 128 steps (51 new runs), one layer is best or tied at every epoch count, so the rule needs runs long enough for depth to help on fresh text. Main limit: the switch lies between 4 and 8 epochs at small scale on CPU.

![](figs/fig1_best_depth.png)

**Figure 1.** From 4 to 16 epochs each added layer costs more loss at width 64; at width 32 with 128 steps one layer is best or tied at every epoch count. (a) Width 64, 488 steps (1M tokens seen): loss above the best depth against layers, one curve per number of unique tokens (epochs = tokens seen divided by unique tokens), each depth at its own best learning rate; stars mark the lowest loss. (b) The same at width 32 and 128 steps (66k tokens seen); 8 and 12 layers were run only on single-epoch text. (c) Least-squares slope of loss against log2 layers for each curve (width 32: 1 to 4 layers); above zero, fewer layers are better. Weakest settings: at width 64 the best depth sits at the edge of the tested range in 3 of 4 rows and there is no 2-epoch row; at width 32 the slope does not rise steadily with the epochs.

## 1 Introduction

A transformer's depth is its number of layers. At width 64 each layer adds about 53k block parameters, so a 1-layer model has 53k and a 6-layer model 321k (185k and 452k with the embeddings and output head). When the text is limited, a fixed number of training steps means reading the same text several times. Each pass is an epoch, and the epoch count R is tokens seen divided by unique tokens.

Published rules give no direct answer for depth. Kaplan et al. (2020) find that shape barely matters at fixed parameters on fresh text. Liu et al. (2024, MobileLLM) find that small models should be deep and thin. Muennighoff et al. (2023) fit a data-constrained scaling law for model size, not shape. A 2026 study of repeated tokens (arXiv 2610.05591) prices repetition with one variable, z = (R - 1) N / U for N parameters and U unique tokens, again for size. None reports the best depth at a fixed width and step budget as the unique text shrinks, with the learning rate retuned for every depth.

We ask: at a fixed number of unique tokens, which depth gives the lowest loss, and does that depth shrink with fewer unique tokens? We find:

1. **From 4 to 16 epochs, each added layer costs more.** At width 64 the loss change per doubling of layers is -0.046, +0.050 and +0.141 at 4, 8 and 16 epochs, and the best depth falls from 6 layers to 1 (Section 3.1). Weakest: 3 of 4 best depths are at the edge of the tested range, there is no 2-epoch row, and from 1 to 4 epochs the slope does not change.
2. **At 8 and 16 epochs, removing layers beats shrinking the width.** The 1-layer model at width 64 beats the 3-layer model at every width from 16 to 192, by 0.03 at 8 epochs and 0.06 at 16 epochs; at equal parameters it beats the 3-layer model at all four epoch counts (Section 3.2). Weakest: the 8-epoch margin is 0.03, about twice the run-to-run noise.
3. **The published repeated-token cost law picks the depth.** Added to each depth's fresh-data loss, it picks depths within 0.014 loss of the best on average at width 64; the fresh-data depth, a depth shrunk by Muennighoff et al.'s effective data and the deepest depth lose 0.07-0.13 (Section 3.3). Weakest: its largest miss is 0.05, at 4 epochs, and at width 32 every rule but one ties.
4. **Very short runs favor one layer whatever the repetition.** At width 32 with 128 steps, 1 layer is best or tied at 1, 4, 8 and 16 epochs, and 12 layers lose 0.39 on fresh text (Section 3.1). This bounds claim 1 to runs in which depth helps on fresh text.

Who it is for: anyone training a small model on a small fixed corpus who must choose the depth before training.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. One peak learning rate is shared by both, with 5% warmup and cosine decay to zero. No weight decay. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens.

**Limited text.** With U unique tokens, training draws windows only from the first U tokens of the training split, so a run that reads T tokens makes R = T / U epochs. Validation loss is measured on held-out tokens.

**Setting A (width 64, reused).** 488 steps of 16 windows of 128 tokens (1M tokens seen), 4 attention heads, 1, 2, 3 and 6 layers, unique tokens 62k, 125k, 250k and 1M (16, 8, 4 and 1 epochs), 5 to 9 learning rates per cell a factor 1.4 to 2 apart, validation on 65,536 tokens. The same setting has a 3-layer width sweep (widths 16 to 192, 45k to 1.7M total parameters, one head per 16 dimensions), used in Section 3.2. All 322 rows come from earlier small-scale studies on the same code and data.

**Setting B (width 32, new).** 128 steps of 8 windows of 64 tokens (66k tokens seen), 2 heads, 1, 2 and 4 layers at 66k, 16k, 8.2k and 4.1k unique tokens (1, 4, 8 and 16 epochs), and 8 and 12 layers at 66k only; 79k to 226k total parameters; 3 or 4 learning rates per cell a factor 2 apart; validation on 16,384 tokens. These 51 runs were trained on a shared 4-core CPU server, one thread each, 4 to 30 s per run. The step count is low so that a 12-layer run stays under 30 s there, and 8- and 12-layer runs on repeated text were dropped because the server was busy.

**Best learning rate and best depth.** For every cell the best loss is the vertex of a parabola in log learning rate through the best rate and its two neighbours, or the best tested loss when the best rate sits at the edge of the grid (flagged). The best depth is the depth with the lowest loss; when it has tested neighbours on both sides we also report the vertex of a parabola in log depth. Run-to-run noise of one short run is about 0.01-0.02 loss.

## 3 Results

| unique tokens (epochs) | 1 layer | 2 | 3 | 6 | best depth |
|---|---|---|---|---|---|
| 62k (16) | **5.001** | 5.107 | 5.187 | 5.367 | 1 (edge) |
| 125k (8) | **4.636** | 4.656 | 4.718 | 4.756 | 1 (edge) |
| 250k (4) | 4.374 | 4.304 | 4.297 | **4.250** | 6 (edge) |
| 1M (1) | 4.256 | 4.178 | **4.147** | 4.168 | 3.6 |
| total parameters | 185k | 238k | 291k | 452k | |

**Table 1.** Width 64, 1M tokens seen: the best depth is 3-6 layers at 1-4 epochs and 1 layer at 8-16 epochs. Validation loss of each depth at its own best learning rate; bold marks the lowest loss in a row. No best learning rate sits at the edge of its grid. Only the 3-layer model has a 2-epoch row (500k unique tokens), so 2 epochs is left out.

| unique tokens (epochs) | 1 layer | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| 66k (1) | **5.014** | 5.049 | 5.126 | 5.287 | 5.401 |
| 16k (4) | **5.512** | 5.537 | 5.539 | | |
| 8.2k (8) | 5.806 | **5.803** | 5.807 | | |
| 4.1k (16) | **6.041** | 6.105 | 6.121 | | |
| total parameters | 79k | 92k | 119k | 173k | 226k |

**Table 2.** Width 32, 128 steps (66k tokens seen): one layer is best or within 0.003 of the best at every epoch count. Same method as Table 1. The 12-layer best learning rate sits at the high edge of its grid.

### 3.1 The best depth at a fixed width

**Width 64.** On single-epoch text the loss falls from 1 to 3 layers (4.256 to 4.147) and rises slightly at 6 (4.168), a best depth of 3.6. At 4 epochs it keeps falling up to 6 layers (4.250). At 8 epochs 1 layer is best, and at 16 epochs every added layer costs loss: 2, 3 and 6 layers lose 0.11, 0.19 and 0.37 to 1 layer. Figure 1c sums up each row by the slope of loss against log2 layers: -0.035 at 1 epoch, -0.046 at 4, +0.050 at 8 and +0.141 at 16. From 4 to 16 epochs the slope rises by about 0.09 per doubling of the epochs, in two equal steps rather than one jump; from 1 to 4 epochs it does not change beyond noise. The best learning rate falls with the epochs at every depth (for 1 layer from 0.0069 at 1 epoch to 0.0010 at 16), so a comparison at one shared learning rate would mix the two effects.

**Width 32 at 128 steps.** Here 1 layer is best or tied at every epoch count, including single-epoch text, where 12 layers lose 0.39 to 1 layer. With only 128 steps deep models do not finish learning even on fresh text, the regime in which the depth-width starter found the shallowest shape best. The slope over 1 to 4 layers is 0.056, 0.014, 0.001 and 0.040 at 1, 4, 8 and 16 epochs, so repetition adds no steady depth cost on top. Claim 1 therefore needs runs long enough that depth helps on fresh text.

### 3.2 Removing layers against shrinking the width

![](figs/fig2_fixed_params.png)

**Figure 2.** At 8 and 16 epochs the 1-layer model lies below the whole 3-layer width curve; at 4 epochs the 6-layer model does. Validation loss against total parameters for the 3-layer model at widths 16 to 192 (grey line, widths labelled) and for 1, 2 and 6 layers at width 64, each at its own best learning rate, 1M tokens seen.

The width study on the same runs (scarce-text-width starter) finds that the best 3-layer width shrinks with the epoch count, to 23 at 16 epochs. Figure 2 asks whether removing layers does better than shrinking the width. At 16 epochs the best 3-layer model of any width loses to the 1-layer width-64 model by 0.06 (5.063 at width 32 against 5.001; width 24 in the width study gives 5.028), and at 8 epochs by 0.03 (4.667 at width 32 against 4.636). At 4 and 1 epochs the best 3-layer width beats the 1-layer model by 0.08 and 0.21, because there wider 3-layer models are better.

At equal parameters, read off the 3-layer width curve by interpolation in log parameters, the 1-layer model wins at every epoch count. At equal total parameters (185k, between widths 48 and 64) its lead is 0.004, 0.016, 0.037 and 0.157 at 1, 4, 8 and 16 epochs, growing with the epochs. At equal block parameters (53k, between widths 32 and 48) the lead is 0.085, 0.078, 0.033 and 0.099, with no trend. So a shallow, wide model wins at equal size whether or not text repeats, as the depth-width starter found on fresh text; whether its lead grows with the epochs depends on how parameters are counted. The 6-layer model, compared the same way at equal total parameters, is mixed: it wins by 0.03-0.05 at 4 and 8 epochs and loses by 0.07-0.13 at 1 and 16 epochs.

### 3.3 Five rules for the best depth

| # | Rule | Source | Depth at width 64 | Mean regret, width 64 | Mean regret, width 32 | Largest |
|---|---|---|---|---|---|---|
| 1 | Shape barely matters: fresh-data best depth | Kaplan et al. 2020 | 3.6 | 0.092 | 0.001 | 0.235 |
| 2 | Fresh-data depth shrunk by effective data (our reading) | Muennighoff et al. 2023 | 2.4-3.6 | 0.067 | 0.001 | 0.142 |
| 3 | Repeated-token cost 0.0203 z^1.07 bits per byte, published coefficient | arXiv 2610.05591 (2026) | 1-3.6 | **0.014** | 0.001 | 0.049 |
| 4 | Deep and thin | Liu et al. 2024 | 6 | 0.127 | 0.124 | 0.387 |
| 5 | 20 unique tokens per parameter | Hoffmann et al. 2022 | 1 | 0.058 | 0.001 | 0.124 |
| | Always 1 layer (plain row) | | 1 | 0.058 | 0.001 | 0.124 |

**Table 3.** For choosing the depth before training, the published repeated-token cost law comes closest: on average 0.014 loss above the best depth at width 64. Regret is the loss at the predicted depth (read off a straight line in log depth between tested depths, clipped to the tested range) minus the lowest loss at that number of unique tokens. Rule 3 adds the cost term, with z = (R - 1) N / U and N the block parameters, to each depth's measured fresh-data loss at the same step budget, and picks the minimum. Rule 2 multiplies the fresh-data best depth by the effective-data ratio of Muennighoff et al. (half-life 15.4 epochs); the paper gives no depth rule, so this is our reading. Rule 5 predicts less than one layer everywhere here, so it equals the 1-layer row. At width 32 the fresh-data best depth is already 1, so every rule except rule 4 picks 1 layer and scores within 0.003.

The cost law works here because its penalty grows with the block parameters N, and at a fixed width N grows with depth: at 16 epochs and 62k unique tokens, z for 6 layers is 6 times z for 1 layer, enough to outweigh the 0.09 that 6 layers gain on fresh text.

## 4 Related work

**Closest.** Muennighoff et al. (2023) fit a scaling law for data-constrained training in which repeated tokens and excess parameters decay in value, from 10M to 9B parameters with an Adam-type optimizer, and use it to choose model size and epochs; they do not vary shape at a fixed size. The 2026 repeated-token study (arXiv 2610.05591) prices a repeated token with z = (R - 1) N / U under Muon at 23M-2B parameters and finds that larger models tolerate fewer epochs. Lovelace et al. (2026) add an overfitting penalty to the loss law, and Xue et al. (2023) find that repeating data hurts larger models more. The gap this paper takes: the measured best depth at a fixed width and step budget as the unique tokens shrink, every depth at its own best learning rate, a comparison of removing layers against shrinking the width, and a score of five rules.

**Shape.** Kaplan et al. (2020) find that depth and width matter little at fixed parameters on fresh text. Liu et al. (2024, MobileLLM) find that deep, thin models are better below 1B parameters. Dey et al. (2025, CompleteP) show that scaling each layer's output by 1/depth keeps deeper shapes efficient. van Biljon et al. (2020) find that shallow models are best for machine translation on small corpora, the nearest result on depth with little data, for encoder-decoder translation rather than language-model pretraining.

**Related small-scale results.** The scarce-text-width starter finds that the best 3-layer width is set by the epoch count; the depth-width starter finds that at fixed parameters on fresh text the shallowest shape wins under plain residuals. This paper varies depth under repetition, which neither covers.

## 5 Limits and open questions

All models have at most 12 layers and fewer than 0.5M parameters, trained for at most 1M tokens on CPU; no GPU check has been run. At width 64 the depths are 1, 2, 3 and 6, so the best depth is only bounded in 3 of 4 rows (at least 6 at 4 epochs, at most 1 at 8 and 16 epochs), and there is no 2-epoch row because only the 3-layer model was run at 500k unique tokens; the change from deep to shallow best depth lies in the single gap between 4 and 8 epochs, although the depth slope rises steadily from 4 to 16 epochs. The 1-layer model was run only at width 64, so a 1-layer model of another width may do better still. The width-32 setting uses only 128 steps, far from converged; its 8- and 12-layer runs exist only on single-epoch text, its learning-rate grids are coarse (a factor 2), and the parabola fit can move a cell by 0.01-0.03. No run uses weight decay, and every model uses plain residual connections; both may change how much repetition costs a deep model (Lovelace et al. 2026; Dey et al. 2025). Every model uses Muon on its block matrices and no Adam-only run exists, so nothing here is shown to be specific to Muon. Open questions with run commands are listed in direction/IDEAS.md.

Closest paper: Muennighoff et al. 2023, Scaling Data-Constrained Language Models (arXiv:2305.16264).

## References

- Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., and Raffel, C. Scaling data-constrained language models. arXiv:2305.16264, 2023.
- What is a repeated token worth? The scaling geometry of multi-epoch pretraining. arXiv:2610.05591, 2026.
- Lovelace, J., et al. Prescriptive scaling laws for data constrained training. arXiv:2605.01640, 2026.
- Xue, F., Fu, Y., Zhou, W., Zheng, Z., and You, Y. To repeat or not to repeat: Insights from scaling LLM under token-crisis. arXiv:2305.13230, 2023.
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv:2001.08361, 2020.
- Liu, Z., Zhao, C., Iandola, F., Lai, C., Tian, Y., Fedorov, I., et al. MobileLLM: Optimizing sub-billion parameter language models for on-device use cases. arXiv:2402.14905, 2024.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.
- Dey, N., Zhang, B. C., Noci, L., Li, M., Bordelon, B., Bergsma, S., Pehlevan, C., Hanin, B., and Hestness, J. Don't be lazy: CompleteP enables compute-efficient deep transformers. arXiv:2505.01618, 2025.
- van Biljon, E., Pretorius, A., and Kreutzer, J. On optimal transformer depth for low-resource language translation. arXiv:2004.04418, 2020.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
