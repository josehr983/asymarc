# Benchmarks

**The computer.** Intel Arc Pro B60 (24 GB, 452 GB/s measured) and Arc Pro B50 (16 GB, 223 GB/s measured), Core i5-14500, 16 GB of RAM, Windows 11 with WSL2 (7 GB) and Ubuntu 26.04. Compute runtime 26.44, oneAPI 2026.2. Muse Glimmer 1.5 30B, official INT4 weights, with the official DFlash-2 drafter. December 2026.

**The settings.** The defaults: 303,104 tokens of context, reasoning `low`, greedy.

- [Through the API](#through-the-api)
- [Longer contexts](#longer-contexts)
- [One card or two](#one-card-or-two)
- [Against llama.cpp](#against-llamacpp)
- [Images](#images)
- [Quality](#quality)
- [How to read these numbers](#how-to-read-these-numbers)

## Through the API

`python3 bench/bench_server.py`: eight tasks about a long piece of real source code (this engine's own), 400 tokens each.

| Tokens of context | First token, cold | Reading | Writing, all tasks | prose | code | JSON | Spanish | review | tests | rewrite | chat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2,009 | 0.64 s | 3,135 tok/s | **113 tok/s** | 126 | 169 | 119 | 82 | 104 | 111 | 149 | 91 |
| 8,063 | 2.47 s | 3,260 tok/s | **109 tok/s** | 108 | 136 | 166 | 77 | 113 | 115 | 127 | 79 |
| 29,895 | 9.38 s | 3,187 tok/s | **108 tok/s** | 99 | 112 | 136 | 79 | 96 | 135 | 235 | 78 |

*First token, cold* includes everything: the HTTP request, the tokenizer, reading the whole prompt and choosing the first token. With the context already kept, the other seven tasks started to answer in 0.15 to 0.18 s.

## Longer contexts

| Tokens of context | First token, cold | Reading | Writing, all tasks | prose | code | JSON | Spanish | review | tests | rewrite | chat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 107,820 | 40 s | 2,721 tok/s | **101 tok/s** | 90 | 102 | 129 | 71 | 90 | 126 | 165 | 87 |
| 293,303 | 148 s | 1,986 tok/s | **87 tok/s** | 81 | 98 | 114 | 62 | 70 | 106 | 149 | 72 |

## One card or two

The same engine and prompts, with the two cards, with the B60 alone and with the B50 alone.

| | B60 alone | B50 alone | B60 + B50 | Gain over the B60 |
|---|---|---|---|---|
| Reading 4,096 tokens | 2,139 tok/s | 1,162 tok/s | **3,366 tok/s** | +57 % |
| Reading 32,000 tokens | 2,007 tok/s | not measured | **3,150 tok/s** | +57 % |
| Writing, no drafts, all four texts | 30.7 tok/s | 15.2 tok/s | **42.6 tok/s** | +39 % |
| Writing with DFlash-2: JSON | 201.6 tok/s | does not fit | **249.0 tok/s** | +24 % |
| Writing with DFlash-2: Code | 234.8 tok/s | does not fit | **313.3 tok/s** | +33 % |
| Writing with DFlash-2: Spanish | 60.0 tok/s | does not fit | **85.4 tok/s** | +42 % |
| Writing with DFlash-2: Mixed | 134.8 tok/s | does not fit | **187.4 tok/s** | +39 % |

## Against llama.cpp

The same computer, the same four texts, 300 tokens each, greedy. llama.cpp at commit `79513e8f` (December 19, 2026), SYCL backend, Meta's official GGUF and DFlash-2, on the B60 alone. Its two ways of dividing the model with the B50 were slower than that: 20.3 tok/s by tensors and 19.3 by layers, without drafts. Its Vulkan backend was not measured.

| | llama.cpp, B60 | asymarc, B60 | asymarc, B60 + B50 |
|---|---|---|---|
| Reading 2,048 tokens | 206 tok/s | 2,191 tok/s | **3,478 tok/s** |
| Writing, no drafts | 25.7 tok/s | 30.7 tok/s | **42.6 tok/s** |
| Writing with DFlash-2: JSON | 124.6 tok/s | 201.6 tok/s | **249.0 tok/s** |
| Writing with DFlash-2: Code | 150.3 tok/s | 234.8 tok/s | **313.3 tok/s** |
| Writing with DFlash-2: Spanish | 33.0 tok/s | 60.0 tok/s | **85.4 tok/s** |
| Writing with DFlash-2: Mixed | 63.0 tok/s | 134.8 tok/s | **187.4 tok/s** |

llama.cpp is a general engine that runs hundreds of models on almost any hardware. This one runs a single model on one kind of card. The comparison says what that specialization is worth, not which one is better.

## Images

Time of the image encoder. Afterwards the image's tokens are read like any others. llama.cpp's encoder was measured on the same B60.

| Picture | Tokens | asymarc | llama.cpp |
|---|---|---|---|
| 640 x 480 | 391 | 0.21 s | 0.72 s |
| 1280 x 800 | 1,260 | 0.51 s | 2.6 s |
| 1000 x 1300 | 1,692 | 0.66 s | 4.1 s |
| 3840 x 2400 | 4,000 | 1.8 s | 16.8 s |

The first picture of each size takes up to a second more, while oneDNN prepares its kernels. The encoder itself takes one or two seconds to start with the first image.

## Quality

What the fast arithmetic costs: the model's loss on real text as asymarc computes it (INT8 activations, which is how Meta trained these weights, and a 4-bit KV cache in the global layers), against the same engine with 16-bit activations and a 16-bit KV cache. `python3 bench/bench_quality.py` with any text repeats it.

| Text | Tokens | Loss in 16 bits | Change as shipped | Same most probable token |
|---|---|---|---|---|
| C++: `llama-context.cpp` of llama.cpp | 8,192 | 0.7970 | +0.0015 ± 0.0012 | 98.2 % |
| English: the README of llama.cpp | 2,066 | 1.2834 | +0.0029 ± 0.0020 | 98.6 % |
| English: this repository's `architecture.md` | 3,448 | 1.7654 | +0.0049 ± 0.0024 | 96.6 % |
| Spanish: technical notes | 8,192 | 1.7325 | +0.0054 ± 0.0018 | 95.9 % |
| **All** | 21,898 | 1.3453 | +0.0036 ± 0.0009 | 97.1 % |

The loss is in nats per token, and lower is better. A change within two standard errors (the ± is one) means that the text cannot tell the two apart. Over all four the cost shows, and it is small: the loss grows by 0.3 %.

The drafts cost nothing: with them and without them the text is the same, token by token (`tests/test_engine.py`).

## How to read these numbers

- **Writing speed depends on the text,** because it depends on how much the drafter guesses. The best and worst tasks differ by almost three times. Any single number, here or elsewhere, hides that.
- **Text that repeats itself flatters** an engine that drafts and copies. The context used here is real source code, and a model that falls in a loop is not a fast model.
- **Reading is measured cold.** A random first line keeps the server from reusing an earlier prompt.
- **These are measurements of one computer,** each with one or two runs. Differences of 2 or 3 % mean nothing.
