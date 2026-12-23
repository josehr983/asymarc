# asymarc

**One language model on two *different* Intel Arc GPUs, faster than on either of them.**

asymarc is an inference engine for Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) on an Arc Pro B60 (24 GB) and an Arc Pro B50 (16 GB). The B50 has half the memory bandwidth of the B60, and adding a slower card usually makes a model slower: the fast one ends up waiting. Here every layer is divided so that both cards finish at the same time, and one single request uses both.

| | B60 alone | B50 alone | **B60 + B50** |
|---|---|---|---|
| Reading a prompt | 2,139 tok/s | 1,162 tok/s | **3,366 tok/s** |
| Writing, no drafts | 30.7 tok/s | 15.2 tok/s | **42.6 tok/s** |
| Writing with DFlash-2 | 120 tok/s | does not fit | **165 tok/s** |

That is how a pair should behave: it reads as fast as both cards added together, and without drafts it writes at 93 % of their sum.

It runs the official INT4 weights with the official DFlash-2 drafter, reads images, holds 303,104 tokens of context, and serves an OpenAI-compatible API. It was developed on Windows 11 with WSL2.

## Speed

Measured through the HTTP API with real source code as context, on a PC with a Core i5-14500 and 16 GB of RAM:

| Tokens of context | First token, cold | Reading | Writing, average of 8 tasks |
|---|---|---|---|
| 2,009 | 0.64 s | 3,135 tok/s | **113 tok/s** |
| 8,063 | 2.47 s | 3,260 tok/s | **109 tok/s** |
| 29,895 | 9.38 s | 3,187 tok/s | **108 tok/s** |
| 107,820 | 40 s | 2,721 tok/s | **101 tok/s** |
| 293,303 | 148 s | 1,986 tok/s | **87 tok/s** |

[docs/benchmarks.md](docs/benchmarks.md) has every task, the comparison with one card and with llama.cpp, the quality checks, and how to repeat it all.

## How it does it

- **Writing: every matrix is cut by bandwidth.** The B60 computes two thirds of each MLP and of the output head, the B50 the other third, at the same time. What crosses between them is INT8 and goes through host memory, since WSL2 has no direct path between cards.
- **Reading: both cards have the whole model** and take turns with blocks of the prompt. A planner that knows how fast each card is chooses the size of every block so that neither waits.
- **Kernels written for this format.** 4-bit weights by INT8 activations on the XMX units, with the weights stored in the order the hardware takes them. A step that writes one token uses 94 % of the memory bandwidth its division allows.
- **Drafts in a tree.** Each step checks up to 15 guessed tokens, on several branches, as many as pay off on these cards. Text that repeats something from the context is copied up to 31 tokens at a time.
- **The same text with and without drafts.** The result of a token does not depend, not even in the last bit, on how many others are verified with it. The tests check it.
- **300,000 tokens in 4 bits.** The global layers keep their context in the 4-bit form of Meta's own recipe, and the attention computes on it as integers.

[docs/architecture.md](docs/architecture.md) explains each point, including what was tried and did not help.

## What you need

- An **Arc Pro B60 and an Arc Pro B50**. Other pairs of Battlemage cards should work after [measuring them](docs/other-cards.md), but nobody has tried yet.
- **Windows 11 with WSL2 and Ubuntu 26.04.** Native Ubuntu 26.04 should work too; it has not been tested.
- 16 GB of RAM.
- 25 GB of disk for Linux, the tools and the model, and some 20 GB more for the paging file of Windows.
- The current Intel Arc driver.

## Install

On Windows, set up WSL2 first: [docs/wsl2.md](docs/wsl2.md#setting-up-windows). Then, inside Ubuntu:

```bash
git clone https://github.com/josehr983/asymarc && cd asymarc
scripts/install-deps.sh       # compiler, GPU driver and Python packages, 1.5 GB; asks for your password for apt
scripts/download-model.sh     # the model and the drafter, 18 GB; if it stops, run it again
scripts/build.sh              # about 2 minutes; with less than 8 GB of RAM: JOBS=2 scripts/build.sh
scripts/serve.sh              # ready in about 15 seconds
```

`install-deps.sh` adds two apt sources (Intel's oneAPI and the kobuk-team graphics PPA) and holds their packages, the system's GPU driver among them, at tested versions; deleting `/etc/apt/preferences.d/xenithium-deps.pref` releases them. The engine itself uses a newer driver, unpacked in your home folder.

## Use

The server is at `http://127.0.0.1:8000/v1`, and the model is called `muse-glimmer-1.5-30b`. Any client of OpenAI's API works: Open WebUI, Cline, the `openai` packages.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Write a haiku about two unequal friends."}]
}'
```

With an image:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
picture = base64.b64encode(open("invoice.jpg", "rb").read()).decode()
answer = client.chat.completions.create(
    model="muse-glimmer-1.5-30b",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + picture}},
        {"type": "text", "text": "What is the total?"},
    ]}],
)
print(answer.choices[0].message.content)
```

The model thinks before it answers, and that counts as written tokens: leave `max_tokens` at 2,000 or more.

Stop it with `scripts/serve.sh stop`. Ports, keys, context, reasoning effort and access from other computers are in [docs/configuration.md](docs/configuration.md).

## Limits

- **One model.** The kernels are written for the shapes and the weight format of Muse Glimmer 1.5 30B INT4.
- **One request at a time.** The others wait their turn.
- **Greedy.** It always writes the most probable token; `temperature` and `top_p` are ignored.
- **No video.** The model accepts it, this engine does not.
- **The B50 is almost full** with 303,104 tokens of context. Do not connect a screen to it.
- **No password by default**, and it only listens on this computer. [Read this](docs/configuration.md#from-other-computers) before opening it to others.

## Tests

```bash
.venv/bin/python tests/test_server.py                     # the HTTP server, without a GPU
scripts/gpu.sh .venv/bin/python tests/test_engine.py      # with the server stopped: rows bit by bit, drafts, kept context
.venv/bin/python tests/test_images.py                     # with the server running
```

## Has this been done before?

Dividing work between unequal processors is an old idea, and there is research on it for language models, such as [HexGen](https://arxiv.org/abs/2311.11514) for GPUs of different kinds and [HeteroInfer](https://arxiv.org/abs/2501.14794) for the GPU and NPU of a phone. llama.cpp can spread a model over different GPUs, but on this pair [it was slower than the B60 alone](docs/benchmarks.md#against-llamacpp). A search in December 2026 did not find another engine that makes two unequal Arc cards faster than the best of them on a single request. If you know one, open an issue and it will be linked here.

**With equal cards, use [B-Line](https://github.com/nxtlvlyt/b-line).** Parts of asymarc come from it. It runs this model and others on one, two or four equal Arc cards, answers several requests at once and has many features that are missing here. Its documentation marks mixed pairs as not measured, and they are the case that asymarc is for.

## Credits

- **[Xenithium](https://github.com/Niluthon/Xenithium)** by Niluthon and **[B-Line](https://github.com/nxtlvlyt/b-line)** by nxtlvltech (Apache 2.0). asymarc is not written from zero: its runtime for two cards, its checkpoint reader and several base kernels come from there. [THIRD_PARTY.md](THIRD_PARTY.md) says exactly which.
- **Meta** for Muse Glimmer 1.5, its INT4 recipe and its DFlash-2 drafter.
- The authors of [DFlash](https://arxiv.org/abs/2602.06036) and [DDTree](https://arxiv.org/abs/2604.12989), for the ideas behind the drafts.

This project is not affiliated with Intel, Meta or the authors above.

## License

[MIT](LICENSE), except for the files listed in [THIRD_PARTY.md](THIRD_PARTY.md), which keep the Apache License 2.0. The weights of the model have their own license.
