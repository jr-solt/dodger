# Lexicon: next-word prediction with fading neuron traces (local rules only)

Add-on experiment for the dodger repo. Same principle as the video agent: predict the next pattern and learn from the error. Words instead of frames. No backprop. Every weight change uses only signals available at that connection.

## Core idea
Each word is a fixed sparse pattern of neurons. When a word arrives, its neurons fire at 1, and every active neuron fades on each later step. The resulting image encodes order (brightness), topic (repetition) and relevance (surprise). A predictor reads the image and guesses the next word's pattern.

## Spec

**Tokens**
- Lowercase, split on whitespace and punctuation.
- Drop only articles: `a`, `an`, `the`. Keep everything else (`not`, `from`, `to`, pronouns, ...). Meaning depends on them.

**Word patterns**
- N = 2000 neurons, K = 40 active per word (sparse random code, seeded by a hash of the word so it's stable).
- Vocabulary is built from the dataset. Unknown words get a new pattern on first sight.

**Traces (per neuron: brightness `a`, decay rate `d`)**
- Every step: `a *= d` for all neurons.
- When a word fires:
  - If its neurons are still active (a > 0.05): `a = min(1 + 0.01 * repeats, 1.05)`, the repetition boost.
  - Otherwise: `a = 1`.
  - Set `d` for those neurons from surprise (below).
- Multi-timescale: three grids with different base decay rates, 0.5 (grammar), 0.8 (phrase), 0.95 (topic). The predictor sees all three concatenated.

**Surprise-modulated decay (importance)**
- `surprise = 1 - overlap(predicted pattern, actual pattern) / K`, in [0, 1].
- `d = d_base + (d_max - d_base) * surprise`, with `d_max = 0.97`.
- Predictable words fade fast. Surprising words linger. Filler words should learn to decay fast on their own.

**Predictor**
- Linear: `pred = W @ concat(traces) + b`, output size N.
- Delta rule (local): `W += lr * outer(target - pred, traces)`, where target is the actual next word's pattern (0/1).
- Normalize the trace vector (divisive normalization). Without it, the dodger critic diverged.

**Decoding**
- Predicted word = the vocabulary word whose pattern has the highest summed `pred` over its K neurons.
- Generation: feed the predicted word back in as the next input.

**Q&A dataset**
- Plain text lines: `q what color is sky a blue` (use the markers `q` and `ans`, not `a`, since `a` is dropped). Example: `q what color is sky ans blue end`.
- Training: stream all lines through, predicting each next word.
- Test: feed `q ... ans`, generate until `end` or 10 words.

## Metrics
- Next-word accuracy on training text.
- Exact-answer accuracy on training questions (memorization).
- Exact-answer accuracy on rephrased questions held out from training (generalization).

## Ablations (the actual experiment)
1. Full model.
2. No surprise modulation (fixed decay per grid).
3. No repetition boost.
4. Single grid (0.8 only).
5. Keep articles in. If surprise works, the result should barely change versus the full model.

## Known risks
- Feedback loop: surprise depends on the predictor, and the predictor learns from the traces. Early on everything is surprising, so everything lingers. Log the mean `d` over training and check that it settles.
- Random word patterns overlap by chance; with N=2000, K=40 that's rare, but log collisions.
- Expect memorization plus near-rephrasing, not reasoning or combining facts. That gap is what we're measuring.

## Files to create
- `lexicon/tokens.py`: tokenizer and word → pattern
- `lexicon/traces.py`: multi-timescale traces with boost and surprise decay
- `lexicon/model.py`: predictor, delta rule, decoding
- `lexicon/data.txt`: about 50 small Q&A lines plus about 10 held-out rephrasings
- `lexicon/run.py`: train, evaluate, run ablations, save results to `lexicon/results/`
