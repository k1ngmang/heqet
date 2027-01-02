# Heqet

<img src="assets/heqet-anime-v2.png" width="176" align="left" style="margin-right: 16px;" alt="Heqet with a frog on her head">

**Heqet** is a small language model for chatting in Russian, built with Julia and Flux.

Run it locally with the [trained weights](https://github.com/k1ngmang/heqet/releases/tag/v0.1.0) or train your own model from scratch on text and conversations.

<br clear="left">

## Run with Docker

The only requirement is [Docker](https://docs.docker.com/get-docker/) with Compose. The image installs Julia, the dependencies and the trained weights.

```sh
docker compose run --rm heqet
```

The first run builds the image, which takes a few minutes. The first answer takes several seconds while Julia compiles the model; the next ones are fast. To get a single answer instead of an interactive chat, pass the question.

```sh
docker compose run --rm heqet chat weights/heqet-ru.jls "Привет!"
```

## Setup

Install [Julia](https://julialang.org/downloads/). For a reproducible setup, use **Julia 1.13.5**, the version used to generate [Manifest.toml](Manifest.toml).

From the project root, install and precompile the dependencies.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

## Start a chat

Download [heqet-ru.jls](https://github.com/k1ngmang/heqet/releases/download/v0.1.0/heqet-ru.jls) and save it in the `weights/` directory. Start the chat from the project root.

```sh
julia --project=. heqet.jl chat weights/heqet-ru.jls
```

Type a message in Russian. Use `/reset` to clear the conversation or `/exit` to quit.

## Train a model

Choose a model size (`"5M"` or `"16M"`) in [heqet.toml](heqet.toml).

```toml
[model]
size = "16M"
```

Put your Russian training data in `data/ru` and run `julia --project=. heqet.jl train-ru`.
