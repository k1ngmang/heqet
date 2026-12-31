using Heqet, JSON, Random, Serialization

const ROOT = normpath(joinpath(@__DIR__, "../.."))
const INPUT = joinpath(ROOT, "data", "dialogues")

function table(name)
    lines = eachline(joinpath(INPUT, "$name.tsv"))
    [split(line, '\t'; limit=2) for line in lines if !isempty(line)]
end

function dialogue(source, pairs...)
    messages = [(; role=isodd(i) ? "user" : "assistant", content=String(text))
                for (i, text) in enumerate(pairs)]
    (; messages, source)
end

function examples()
    train, val = NamedTuple[], NamedTuple[]
    rng = Xoshiro(71)
    add(q, a, source) = push!(train, dialogue(source, q, a))
    check(q, a, source) = push!(val, dialogue(source, q, a))

    for (word, answer) in table("terms")
        lower = lowercase(word)
        for q in ("Что такое $word?", "что такое $lower", "$word", lower,
                  "Объясни термин «$word».", "$lower - это", "Дай определение понятия «$word».",
                  "Что значит $word?", "Объясни простыми словами, что такое $word.")
            add(q, answer, "terms")
        end
        check("Подскажи, что означает «$word»?", answer, "terms")
    end

    for (questions, answer) in table("chat")
        for q in split(questions, '|')
            add(q, answer, "chat")
            add(lowercase(rstrip(q, ['.', '?', '!'])), answer, "chat")
        end
    end

    for (country, city) in table("capitals")
        for q in ("Столица $country?", "столица $(lowercase(country))", "Назови столицу $country.",
                  "Какая столица у $country?", "Как называется столица $country?")
            add(q, "$city.", "capital")
        end
        check("Какой город является столицей $country?", "$city.", "capital")
    end

    for a in 0:9, b in 0:9, (op, f) in (("+", +), ("-", -), ("*", *))
        op == "-" && b > a && continue
        result = string(f(a, b), ".")
        add("Сколько будет $a $op $b?", result, "math")
        add("$a$op$b", result, "math")
        check("Посчитай $a $op $b.", result, "math")
    end

    names = split("Аня Маша Миша Вера Лена Артём Игорь Саша Олег Ира Анна Катя Даша Иван Юля Ваня Лиза Егор Мария Петя Максим Дима Алексей Денис Алиса Соня Коля Лев Кира Паша Андрей Тимур Женя Антон Вика Илья Рома Оля")
    for name in names
        greeting = "Приятно познакомиться, $(name)!"
        for q in ("Меня зовут $name.", "Я $name", "Привет, меня зовут $name")
            push!(train, dialogue("name", q, greeting, "Как меня зовут?", "$name."))
        end
        push!(val, dialogue("name", "Моё имя $name.", greeting, "Помнишь моё имя?", "$name."))
    end

    unique!(x -> x.messages, train)
    singles = filter(x -> x.source in ("terms", "chat", "capital"), train)
    starters = [("Привет!", "Привет! Я Хекет. О чём поговорим?"),
                ("привет", "Привет! Я Хекет. О чём поговорим?"),
                ("Как тебя зовут?", "Меня зовут Хекет."),
                ("Можно вопрос?", "Да, спрашивай.")]
    for (i, item) in enumerate(shuffle(rng, singles)[1:480])
        q, a = (m.content for m in item.messages)
        if i % 4 == 0
            push!(train, dialogue("followup", q, a, "Спасибо!", "Пожалуйста!"))
        else
            first_turn = isodd(i) ? rand(rng, starters) : Tuple(m.content for m in rand(rng, singles).messages)
            first_turn[2] == a && continue
            push!(train, dialogue("followup", first_turn..., q, a))
        end
    end
    for (q, a) in (("Что такое Julia?", "Julia — язык программирования для научных вычислений и анализа данных."),
                   ("что такое julia", "Julia — язык программирования для научных вычислений и анализа данных."),
                   ("Кто ты?", "Я Хекет, небольшая языковая модель на Julia."),
                   ("Как дела?", "Всё хорошо, спасибо! А у тебя?"))
        for starter in starters
            push!(train, dialogue("followup", starter..., q, a))
        end
    end
    unique!(x -> x.messages, train)
    shuffle!(rng, train), shuffle!(rng, val)
end

function build(name)
    base = joinpath(ROOT, "runs", "ru")
    dest = joinpath(ROOT, "data", name)
    run = joinpath(ROOT, "runs", name)
    !ispath(dest) && !ispath(run) || error("Выбери новое имя для набора и запуска")
    model, tok = load_model(joinpath(base, "pretrain.jls"))
    train, val = examples()
    questions(rows) = Set(lowercase(strip(x.messages[1].content)) for x in rows)
    @assert isdisjoint(questions(train), questions(val))
    tmp = mktempdir(dirname(dest))
    out = mktempdir(dirname(run))
    for (split, rows) in (("train", train), ("val", val))
        path = joinpath(tmp, "$split.jsonl")
        open(path, "w") do io
            for row in rows
                println(io, JSON.json(row))
            end
        end
        Heqet.prepare_chat(tok, path, joinpath(out, "sft-$split"), model.config.context)
        @assert length(Heqet.dataset(out, "sft", split).offsets) == length(rows) + 1
    end
    cp(joinpath(base, "pretrain.jls"), joinpath(out, "pretrain.jls"))
    serialize(joinpath(out, "data.jls"), (; config=model.config, tok))
    cp(joinpath(INPUT, "heqet.toml"), joinpath(out, "heqet.toml"))
    mv(tmp, dest)
    mv(out, run)
end

if abspath(PROGRAM_FILE) == @__FILE__
    build(only(ARGS))
end
