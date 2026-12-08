# Open questions

Each can start the same day on a CPU. All commands run from the pack root; add `--data data/fineweb_v1024 --seq 128 --batch 16 --steps 488 --eval_tokens 65536 --heads <d/16, at least 1>` to every train.py call unless stated.

1. **Fill 2 epochs at width 64.** Only the 3-layer model has a 500k-unique-token row at 488 steps. Run 1, 2 and 6 layers at unique tokens 499712, 4 learning rates each from 0.002 to 0.016. The claim predicts a best depth of 3 or more; a best depth of 1 at 2 epochs would move the switch point below 4 epochs.
   `python3 testbed/train.py --d 64 --layers 6 --unique_tokens 499712 --lr 0.004 --tag A_L6_U500k`
2. **Is one layer the floor, or would zero help?** At 16 epochs the 1-layer model wins by 0.11 over 2 layers. Run a 0-block model (embedding plus head, a bigram model) at width 64 and 62k unique tokens. If it beats 1 layer, the best depth at 16 epochs is below the tested range.
3. **Does the 1-layer lead hold at other widths?** The only 1-layer rows are at width 64. Run 1 layer at widths 32, 48, 96 and 128 at 62k and 125k unique tokens. If a 1-layer model of some width beats 5.001 at 16 epochs by more than 0.02, the comparison with the best 3-layer width in Section 3.2 grows.
4. **Weight decay.** All runs use none. Repeat the 62k and 125k rows of Table 1 with --wd 0.1 and 1.0. If the 6-layer penalty at 16 epochs drops below 0.1, the depth rule is a no-weight-decay effect.
5. **Longer runs at width 32.** The width-32 setting uses 128 steps, where shallow models win even on fresh text. Repeat it at 512 steps with 4 times the unique tokens (same epochs). The claim predicts that the best depth on fresh text moves above 2 while the gap between 1 and 16 epochs stays.
6. **Layer outputs scaled by 1/depth.** The depth-width starter finds that 1/depth branches make depth nearly free on fresh text. Repeat Table 1 with --res_alpha 1. If the 6-layer penalty at 16 epochs stays above 0.2, repetition hurts depth for a reason other than residual growth.
7. **Train-validation gap per layer.** The rows log seen-token loss. Check whether the extra loss of each added layer at 8 and 16 epochs equals its extra train-validation gap; if so, depth hurts by memorizing, not by optimization.
8. **GPU check.** Repeat Table 1 at 4 times the steps and 4 times the unique tokens (same epochs) with widths 128-256 on one GPU. The epoch account predicts the same switch between 4 and 8 epochs.
