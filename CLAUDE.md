# Grokking on modular addition

Goal: reproduce grokking on (a + b) mod p and recover the Fourier multiplication
algorithm from Nanda et al. 2023, "Progress measures for grokking via mechanistic
interpretability". Results must be real, reproducible, and computed by scripts.

## Spec (Nanda et al. defaults; do not change without asking)
- p = 113. Input sequence [a, b, =], where "=" is token id p. Vocab in = p+1, vocab out = p.
  Predict (a+b) mod p from the final position only.
- All p^2 pairs; random 30% train / 70% test split, determined by seed.
- 1-layer transformer, no LayerNorm: d_model=128, 4 heads (d_head=32), ReLU MLP d_mlp=512,
  learned positional embeddings, untied embed/unembed.
- AdamW, lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98), full-batch, linear warmup over
  first 10 steps, 40,000 steps.
- Cross-entropy computed in float64 (cast logits). Device: CPU (this is an M-series Mac;
  MPS has no float64). Use CUDA only if available.

## Definitions (compute these, never eyeball)
- memorisation_step = first logged step with train_acc >= 0.99
- grokking_step = first logged step with test_acc >= 0.99 that stays >= 0.99 for the rest of training
- Also report test_acc at memorisation_step.

## Engineering rules
- Plain PyTorch. Write the transformer from scratch (~60 lines); I must be able to explain every line.
- Files: data.py, model.py, train.py, analysis/*.py, scripts/*, tests/.
- Config dataclass + CLI flags. Each run writes runs/<name>/{config.json, metrics.csv, checkpoints/}.
- Log every 100 steps: step, train_loss, test_loss, train_acc, test_acc, total param L2 norm.
- Seed python/numpy/torch: same seed gives same split, same init, same curve.
- Never hand-type a number into README, plots or summaries; every number comes from a script reading run files.
- Don't run anything taking more than ~2 min yourself. Give me the command and I'll run it in another terminal.
- Commit after each working stage with a descriptive message.
- If you think part of this spec is wrong, say so before deviating.
