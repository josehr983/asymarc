# Configuration

`scripts/serve.sh` takes its settings from environment variables, or from a file `asymarc.env` in the root of the repository with a line `NAME=value` for each one (start from `asymarc.env.example`). They take effect at the next start.

## The server

| Variable | Default | |
|---|---|---|
| `GLIM_HOST` | `127.0.0.1` | Address to listen on: see [below](#from-other-computers) |
| `GLIM_PORT` | `8000` | |
| `GLIM_API_KEY` | empty | If set, requests need `Authorization: Bearer <key>` |
| `GLIM_NAME` | `muse-glimmer-1.5-30b` | Name of the model for the clients |
| `GLIM_EFFORT` | `low` | Reasoning when a request does not say: `low`, `medium` or `high`. Requests set it with `reasoning_effort` |
| `GLIM_MAX_TOKENS` | `16384` | Longest answer when a request does not say |

## The engine

| Variable | Default | |
|---|---|---|
| `ASYMARC_MODELS` | `~/models` | Folder with the model and the drafter |
| `ZE_AFFINITY_MASK` | `0,1` | The two GPUs to use, **the faster one first**. An integrated GPU has a number too |
| `GLIM_CTX` | `303104` | Tokens of context, a multiple of 256. Less context frees memory on both cards (4.2 KB per token) |
| `GLIM_SPLIT` | `13312` | How many of the 19,968 columns of every MLP the first card computes: a multiple of 256. See [other cards](other-cards.md) |
| `GLIM_CTX1` | the same as `GLIM_CTX` | Context that the second card holds. Beyond it, the first card reads alone |
| `GLIM_KVQ4` | `1` | `0` keeps the global layers' context in 16 bits instead of 4. It takes 3.2 times the memory, so `GLIM_CTX` must go down to about 65536 |
| `GLIM_DRAFTER` | the official one | Folder of the drafter. Empty: no drafts, two to five times slower to write |
| `GLIM_ENGINE_ARGS` | empty | More options for the engine, from the table below |

## Images

| Variable | Default | |
|---|---|---|
| `GLIM_VISION` | `1` | `0`: text only |
| `GLIM_VIS_MAX_TOKENS` | `4096` | Most tokens for an image. With less, large pictures are scaled down, read sooner and take less context |
| `GLIM_VIS_IDLE` | `600` | Seconds without images before the encoder ends and frees 2.2 GB on the first card |

## Options of the engine

For `GLIM_ENGINE_ARGS`, or for running the engine without the server: `scripts/gpu.sh build/asymarc-engine --model ...`.

| Option | Default | |
|---|---|---|
| `--model DIR`, `--dflash DIR` | | The model and the drafter |
| `--serve 1` | | Stay loaded and take requests on standard input ([protocol](architecture.md#a-map-of-the-source)) |
| `--prompt FILE`, `--gen N` | | One run without a server: a file with token ids and how many tokens to write |
| `--ctx N`, `--ctx1 N` | `4096`, `65536` | Context of each card |
| `--i60 N` | `0` | Columns of the MLP on the first card. `0`: the second card takes no part in writing |
| `--batch N`, `--wave N` | `32`, `0` | Largest block of a prompt on the first and on the second card. `--wave 0`: the first card reads alone |
| `--dtree 0` | `1` | Drafts in a line instead of a tree |
| `--copy N`, `--copymax N` | `10`, `31` | Repeated tokens before copying from the context, and how many to copy. `--copy 0`: never |
| `--draft N` | `16` | Length of the drafter's block |
| `--kvq4`, `--a8`, `--cal FILE` | | 4-bit context, INT8 activations for prompts, and the file with the outlier channels |

`GLIM_HEAD_BF16=1` in the environment computes the output head with 16-bit activations, and writes about 10 % slower. Differences only show when two words are almost tied.

## From other computers

The server only answers on this computer unless you change it. To use it from others, set `GLIM_API_KEY` to a key of your own, and then:

- **On Linux:** set `GLIM_HOST=0.0.0.0`.
- **On WSL2:** leave `GLIM_HOST` as it is; Windows does the forwarding. In a PowerShell **as administrator**, with your Linux user name instead of `YOU` and the address of this computer:

  ```powershell
  powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-26.04\home\YOU\asymarc\windows\open-lan.ps1 -Ip 192.168.1.50 -Port 8000
  ```

  The same command with `-Close` undoes it. If the address of the computer changes, or other computers cannot connect after a restart, run it again.

The connection is not encrypted. On a network you do not trust, use a VPN such as Tailscale or WireGuard, or a proxy with TLS in front.

A web page that you open can also send requests to a server on your own computer: the server allows every origin so that chat interfaces in the browser work. If that worries you, set a key.

## HTTP API

| | |
|---|---|
| `POST /v1/chat/completions` | As in OpenAI's API, streamed or not: `messages` (with images in base64), `tools`, `reasoning_effort`, `max_tokens` or `max_completion_tokens`. The reasoning comes in `reasoning_content`. `usage` includes the cached tokens, and `timings` the milliseconds of reading and writing |
| `GET /v1/models` | The model and its context |
| `GET /v1/stats` | What the engine is doing now, and the speed of the last request |
| `POST /v1/cancel` | Ends the request that is running |

Not there: sampling (`temperature`, `top_p` and `seed` are accepted and ignored; the most probable token always wins), several answers per request, `logprobs`, forced JSON schemas, video and links to images.
