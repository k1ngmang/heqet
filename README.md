# Heqet

<img src="assets/heqet-anime-v2.png" width="176" align="left" style="margin-right: 16px;" alt="Хекет с лягушкой на голове">

**Heqet** — компактная языковая модель на Julia и Flux для диалогов на русском языке.

Запустите локальный чат с готовыми весами или обучите собственную модель с нуля на текстах и диалогах.

<br clear="left">

## Сборка приложения

Установите [Julia](https://julialang.org/downloads/). Для воспроизводимой сборки используйте **Julia 1.13.5** — на этой версии создан [Manifest.toml](Manifest.toml).

Из корневой папки проекта установите зависимости и выполните предварительную компиляцию.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
