#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:$PATH"
exec julia --project=. heqet.jl chat runs/ru-short/sft-best.jls
