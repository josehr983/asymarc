# How asymarc works

The model is Muse Glimmer 1.5 30B with Meta's official INT4 weights: 52 dense layers, hidden size 6,656, feed-forward (MLP) size 19,968. In every group of four layers, three attend to the last 2,048 tokens and the fourth, a *global* layer, to the whole context.

The hardware is two different cards, and the numbers that matter are these:

| | Arc Pro B60 | Arc Pro B50 |
|---|---|---|
| Memory | 24 GB | 16 GB |
| Memory bandwidth, measured | 452 GB/s | 223 GB/s |

- [Why two unequal cards are a problem](#why-two-unequal-cards-are-a-problem)
- [Writing: every matrix is cut in proportion](#writing-every-matrix-is-cut-in-proportion)
- [Reading: every card has the whole model](#reading-every-card-has-the-whole-model)
- [The products: 4-bit weights, INT8 activations](#the-products-4-bit-weights-int8-activations)
- [Drafts: a tree, sized by what a step costs](#drafts-a-tree-sized-by-what-a-step-costs)
- [One rule: a row gives the same bits in any company](#one-rule-a-row-gives-the-same-bits-in-any-company)
- [The context](#the-context)
- [Images](#images)
- [What did not help](#what-did-not-help)
- [A map of the source](#a-map-of-the-source)

## Why two unequal cards are a problem

To write one token, a dense model reads all its weights once: 13.7 GB here. Memory bandwidth decides how long that takes, and how the work is divided decides whether the second card helps at all:

| How the work is divided | Time to read the weights | |
|---|---|---|
| B60 alone | 30.2 ms | |
| By layers, 2/3 and 1/3 | 40.6 ms | the cards take turns: **slower than one card** |
| Every matrix in equal halves | 30.6 ms | the B60 waits for the B50: no gain |
| **MLP and output head by bandwidth, 2/3 and 1/3, attention on the B60** | **22.1 ms** | what asymarc does |
| Everything by bandwidth, no cost to join the parts | 20.3 ms | the limit |

(13.67 GB: attention 2.28, MLP 10.69, output head 0.69.) A step of asymarc that writes a single token takes 23.5 ms, 94 % of the bandwidth its division allows.

The usual ways to use several GPUs assume equal ones. That is why adding a smaller card to a larger one often makes a model slower.

## Writing: every matrix is cut in proportion

In each layer, the B60 computes the attention, then both cards compute the MLP at the same time. The B60 has columns 0 to 13,311 of the hidden layer and the B50 the other 6,656. Each card multiplies its columns through `gate`, `up` and `down`, which gives a partial sum of the result, and the two partial sums are added. The output head is cut the same way, by words of the vocabulary.

```mermaid
sequenceDiagram
    participant A as Arc Pro B60
    participant H as Host memory
    participant B as Arc Pro B50
    Note over A: attention, norm
    A->>H: MLP input, INT8, 6,912 bytes per token
    B->>H: reads it
    par at the same time
        Note over A: 2/3 of the MLP
    and
        Note over B: 1/3 of the MLP
    end
    B->>H: its partial sum, INT8, 7,680 bytes per token
    A->>H: reads it
    Note over A: sum, norm, next layer
```

The cards cannot read each other's memory under WSL2, so everything that crosses goes through pinned host memory, 104 times per step: one card's kernels write it and the other's read it, with no copy in between. In this PC the B60 has the processor's slot and moves about 14 GB/s; the B50 hangs from the chipset and moves about 5. Three things keep that cheap:

- **Few bytes.** The input crosses as the INT8 codes that both cards need anyway. The partial sum comes back as INT8 with a scale for every 32 columns, a quarter of the size of 32-bit floats.
- **Few launches.** A kernel launch costs about 2 microseconds, and a step has hundreds. The kernel that ends the B50's product writes the result to host memory and raises a flag. The kernel that waits for it on the B60 also adds it, normalizes, quantizes the input of the next product and sends it (`glimmer_nx.cpp`).
- **One thread waits.** Hundreds of GPU threads polling a flag in host memory slow down the very transfer they wait for. One thread polls; the rest wait for it inside the card.

While a small kernel runs, the memory would be idle. A few extra threads ask for the first tiles of the next matrix, so they are already in the card's L2 cache when the product starts (`glimmer_l2.hpp`).

**Long contexts.** The B60 computes the attention, so the longer the context, the longer the B50 would sit waiting. From about 44,000 tokens on, the B50 takes part of the keys of each global layer, up to 35 % of them, and its sums join the B60's.

## Reading: every card has the whole model

A prompt is many tokens at once, and then arithmetic, not bandwidth, is the limit. Cutting matrices would send far too much data between the cards, so for reading each card has all the weights and the prompt is cut in blocks.

```
B60   | block 1        | block 3        | block 5        |
B50        | block 2        | block 4        | block 6        |
```

Block 2 needs the keys and values of block 1 for a layer only when it gets to that layer itself, and by then block 1 is some layers ahead. So the cards run overlapped, and all that crosses is each block's keys and values, layer by layer, while both keep computing.

This works only if neither card waits, and the B50 is about half as fast. A planner sizes the blocks (`plan_blocks` in `engine/run.cpp`). It has a table with the time each card takes for a block of 64, 128, ... 1,600 tokens and the cost of the global attention by depth, and it searches for the cuts with which both cards finish together. Blocks of the B60 have up to 1,536 tokens, those of the B50 up to 768. [Other cards](other-cards.md) need their own table.

## The products: 4-bit weights, INT8 activations

Meta trained the INT4 model with quantized weights **and** INT8 activations, so the products use the card's systolic arrays (XMX, the `dpas` instruction) in their fastest useful form, INT8 x INT4. Around that:

- **Weights are stored as the instruction's operands.** They are reordered once, while loading, so that a kernel reads a block from memory straight into the registers that `dpas` takes. Nothing is unpacked or staged, and there are no barriers.
- **Fractional offsets.** The weights are `(q + offset) x scale` for each group of 256, with an offset that is not a whole number. The product of the codes is exact in integers; the offsets' part is one more small product with the sums of the activations.
- **Outlier channels.** Some channels of the activations are far larger than the rest and would set the scale of their whole group. When a prompt is read, the 16 worst channels of each matrix go apart, in 16-bit floats. Which ones they are was measured once, over real text, and is in `data/*.cal`.
- **Prompt and step have different kernels.** 64 to 1,536 rows: `glimmer_pf.cpp`, which keeps the arrays busy. 1 to 32 rows: `glimmer_rows.cpp`, which keeps the memory busy.

## Drafts: a tree, sized by what a step costs

Verifying a second token in the same step costs about 0.13 ms, against 23.5 ms for a step of its own. So a small model, Meta's DFlash-2 drafter, proposes what comes next, and the large model checks it all in one step.

- **A tree instead of a line.** The drafter gives 16 candidates for each position and the probability of each one given the word before it. From that, the engine builds a tree with the 15 most probable tokens; with the last one written, a step has up to 16 rows. If the first guess is wrong, the second one may be right.
- **As many nodes as pay off.** Each node adds expected tokens and costs time. The engine knows what each extra row costs on these cards, measures the rest of the step as it runs, and verifies the number of nodes with the most expected tokens per millisecond. Code gets large trees, prose small ones, without asking what kind of text it is.
- **Copies.** When the last 10 tokens or more already appeared in the context, what followed them there is the draft: up to 31 tokens, without running the drafter. This is what makes edits of a long text fast.

The branches of the tree are exact. A branch must see its own ancestors and not its cousins, so each side node has its own copy of the last positions of the KV cache, and the copy that is accepted becomes the context.

Drafts change the speed and nothing else: what comes out is what the model writes without them.

## One rule: a row gives the same bits in any company

Floating-point sums depend on their order. If a kernel adds in one order for one row and in another for eight, the same token gets slightly different numbers depending on how many others are verified with it, and now and then a different word wins. The text would depend on how well the drafter guessed.

So every kernel of a step obeys a rule: **the result of a row depends only on that row.** Partial sums are cut by the position in the text, not by thread or by batch; activations are quantized per row; the kernels that must agree are compiled with `-fp-model=precise`. `tests/test_engine.py` compares each row, bit by bit, alone and in steps of up to 32, in chains and in trees, and then whole texts with and without the drafter.

It is also what makes the engine possible to optimize. A change that alters a single bit in one of these cases is a bug, not "noise".

## The context

- **Global layers** keep keys and values for the whole context, in the 4-bit form Meta's quantization recipe specifies for them: 1.26 GB for 303,104 tokens instead of 4. The attention multiplies them as integers.
- **The other 39 layers** need the last 2,048 positions and keep them in a sliding buffer.
- **The B50 holds a copy,** because it also reads prompts. What was written since the last one crosses when it is needed.
- **The conversation stays.** The next request reads only what is new since the longest common beginning, down to a multiple of 256 tokens. A follow-up question over 30,000 tokens starts to answer in less than 0.2 s.

| Memory with a context of 303,104 | B60 | B50 |
|---|---|---|
| Text | 17.5 of 23.3 GiB | 15.1 of 15.5 GiB |
| While images are used | 19.9 GiB | the same |

## Images

`asymarc-vision` is a separate program. It starts with the first image, turns it into vectors that take their place in the prompt, and ends after ten minutes without images, so its 2.2 GB on the B60 exist only while they are useful. It holds the model's vision tower (50 layers) in the checkpoint's own 4-bit and 8-bit codes, and widens each layer to 16-bit floats as it runs, on oneDNN. Kept context is matched by the content of the image, so a second question about the same picture does not read it again.

## What did not help

Tried and dropped, in case it saves someone the time:

- **Skipping keys** of the attention that barely count: in real text only 0.4 % are negligible.
- **A shorter vocabulary for the drafter:** 4 % faster in prose and 23 % slower in a long text, because it guesses less.
- **Drafting ahead,** before the features of the last step are known: the drafts lost more than the time won.
- **Trees of 23 and 31 nodes:** the same as 16, or worse.
- **The drafter's output head on the B50:** 7.1 ms a pass instead of 6.5.
- **Computing `gate` and `up` on the B50 and `down` on the B60:** the same speed, since what crosses is larger.
- **Other splits:** with a slower link, giving the B50 30 % instead of a third was better by 4 %. Once the link carried INT8, a third won again. The best split belongs to the kernels as much as to the cards, so it is worth measuring after every change.

## A map of the source

| File | What it has |
|---|---|
| `engine/run.cpp` | Loading, the planner, the two pipelines, the drafter, the tree, the protocol with the server |
| `engine/glimmer_pf.*` | Products of a prompt: 64 to 1,536 rows |
| `engine/glimmer_rows.*` | Products of a step: 1 to 32 rows, and the ones that end in host memory |
| `engine/glimmer_nx.*` | What happens between two products: sum, norm, quantization, the link |
| `engine/glimmer_l2.hpp` | Asking for the next weights while a small kernel runs |
| `engine/glimmer_attn.*` | The KV cache and the attention of the windowed layers of a prompt |
| `engine/glimmer_fa.*`, `glimmer_fd.cpp` | Attention over 4-bit keys: a prompt's, and a step's |
| `engine/glimmer_wd.*` | A step's attention over the windowed layers |
| `engine/glimmer_da.*`, `glimmer_df.*` | The drafter's attention and its 16 best candidates |
| `engine/glimmer_vis.cpp` | The image encoder |
| `server/` | The HTTP server, the chat template and tools, the images |
| `wsl/` | A workaround for Intel's driver under WSL2 ([why](wsl2.md)) |
| `third_party/xenithium/` | The runtime and base kernels this is built on ([what was taken](../third_party/xenithium/README.md)) |

The engine and the server talk through standard input and output, one line at a time, so the engine can be used without the server:

| Line to the engine | Answer |
|---|---|
| `<max new tokens> <id> <id> ...` | `PF done total kept ms` while it reads, `T id` for every token, `END prompt written read_ms write_ms steps kept` |
| `IMG <position> <tokens> <hash>` before it | `NEED k`: the path of a file with the vectors of image k is expected (`-` cancels) |
| `SAVE <file>`, `LOAD <file>` | `OK`: the context, to disk and back |
| signal `SIGUSR1` | the request ends early, with its `END` |
