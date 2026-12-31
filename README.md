<table style="border: none; border-collapse: collapse;">
  <tr>
    <td width="200" align="center" valign="middle" style="border: none;">
      <img src="assets/heqet-anime-v2.png" width="176" alt="Хекет с лягушкой на голове">
    </td>
    <td valign="middle" style="border: none;">
      <h1>Heqet</h1>
      <p>Компактная языковая модель на Julia и Flux для диалогов на русском языке.</p>
      <p>Запустите локальный чат с готовыми весами или обучите собственную модель с нуля на текстах и диалогах.</p>
    </td>
  </tr>
</table>

## Сборка приложения

Установите [Julia](https://julialang.org/downloads/). Для воспроизводимой сборки используйте **Julia 1.13.5** — на этой версии создан [Manifest.toml](Manifest.toml).

Из корневой папки проекта установите зависимости и выполните предварительную компиляцию.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

Heqet запускается через Julia. Чтобы проверить сборку, выведите список команд.

```sh
julia --project=. heqet.jl
```

## Первый диалог

Для запуска чата достаточно [готовых весов](weights/heqet.jls). Модель загружает их по умолчанию.

```sh
julia --project=. heqet.jl chat
```

Введите сообщение после приглашения `Вы ›`. Команда `/reset` очищает историю диалога, а `/exit` завершает сеанс.

## Обучение на примере

Деморежим подготовит [небольшой корпус](data/example), обучит модель на текстах, дообучит её на диалогах и откроет чат.

```sh
julia --project=. heqet.jl demo
```

Обучение проходит на CPU. Параметры обоих этапов заданы в секциях `demo.pretrain` и `demo.sft` файла [heqet.toml](heqet.toml). Результаты сохраняются отдельно в `runs/demo/`.

Чтобы снова открыть чат с обученной моделью, укажите путь к её весам.

```sh
julia --project=. heqet.jl chat runs/demo/sft.jls
```
