# Other cards

asymarc is tuned for an Arc Pro B60 with an Arc Pro B50, and that is the only pair it has been tested on. Nothing in it needs exactly those two, but three things must be set for another pair, and all of them can be measured in a few minutes.

**What the cards must have**

- Battlemage (Xe2): the kernels are compiled for `bmg`, with 16-wide XMX units. Alchemist and Xe3 would need other kernels.
- The first card holds the model, the drafter and the context: 16.3 GiB plus 4.2 KB per token of context. 24 GB is comfortable.
- For the second card to help **reading**, it needs the whole model too: 13.9 GiB plus 4.2 KB per token of context. 16 GB is just enough.
- For the second card to help only **writing**, it needs its share of the MLP and of the output head: about 4 GB for a third.

## 1. The order

The first card should be the one with more memory bandwidth, because it also does the attention. `ZE_AFFINITY_MASK` gives the numbers: `ZE_AFFINITY_MASK=1,0` swaps the two.

## 2. The split for writing

`GLIM_SPLIT` is how many of the 19,968 columns of every MLP the first card computes. Start from the bandwidths, and round to a multiple of 256:

```
19968 x bandwidth of the first / (sum of both)

B60 + B50:   19968 x 452 / (452 + 223) = 13371  ->  13312
two equal:   19968 / 2                 =  9984  ->   9984
```

Then try a few hundred columns more and less, and keep the fastest:

```bash
for s in 12800 13056 13312 13568 13824; do
  echo "== $s"; GLIM_SPLIT=$s scripts/gpu.sh .venv/bin/python tests/test_engine.py draft | grep reading
done
```

The text can change by a word from one split to another, when two words are almost tied: the partial sums are cut at another place.

## 3. The blocks for reading

The planner needs to know how long each of your cards takes for a block:

```bash
scripts/gpu.sh .venv/bin/python tools/measure_blocks.py 0
scripts/gpu.sh .venv/bin/python tools/measure_blocks.py 1
```

Each run ends with a line of numbers in braces. They are the two rows of the table `kT` in `plan_blocks()`, in `engine/run.cpp`: change them and build again. Without this step everything still works, but one card will wait for the other.

## A smaller second card

If the second card cannot hold the whole model, let the first one read alone. The second then holds only its columns of the MLP and its rows of the output head, and takes part in the writing:

```bash
GLIM_ENGINE_ARGS="--wave 0" scripts/serve.sh
```

On the B60 and the B50 this reads 2,006 tok/s (3,182 with both cards) and writes 155 tok/s (165), with 4.2 GB in use on the B50.

## One card

```bash
GLIM_SPLIT=0 GLIM_ENGINE_ARGS="--wave 0" scripts/serve.sh
```

[The benchmarks](benchmarks.md#one-card-or-two) say how fast a B60 is alone.

## Tell us

If you run it on other cards, please open an issue with the model of the cards, the split, the two rows of the table and the output of `bench/bench_server.py`. It would be useful to others.
