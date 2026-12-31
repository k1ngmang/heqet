#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:$PATH"
echo "Heqet · загрузка Julia"
exec /usr/bin/caffeinate -i julia --project=. --threads=4 heqet.jl train runs/ru "$@"
