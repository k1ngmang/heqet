const ROLES = Dict("system" => SYSTEM, "user" => USER, "assistant" => ASSISTANT)

message(tok, role, content) = [role; encode(tok, strip(content)); EOT]

function conversation(tok, messages)
    ids = [BOS]
    mask = Bool[false]
    expected = USER

    for (i, msg) in enumerate(messages)
        role = ROLES[msg["role"]]
        text = msg["content"]
        isempty(strip(text)) && error("Пустое сообщение")
        if !(i == 1 && role == SYSTEM)
            role == expected || error("Ожидалось чередование user и assistant")
            expected = role == USER ? ASSISTANT : USER
        end

        turn = message(tok, role, text)
        append!(ids, turn)
        push!(mask, false)
        append!(mask, fill(role == ASSISTANT, length(turn) - 1))
    end

    expected == USER && any(mask) || error("Диалог должен заканчиваться ответом")
    ids, mask
end

function prepare_text(tok, path, prefix, context)
    open(prefix * ".bin", "w") do io
        for line in eachline(path)
            isempty(strip(line)) && continue
            write(io, UInt16.([BOS; encode(tok, line); EOT]))
        end
    end
    n = filesize(prefix * ".bin") ÷ sizeof(UInt16)
    n > context || error("Слишком мало текста в $path, нужно больше $context токенов")
    println(basename(path), " — ", n, " токенов")
end

function prepare_chat(tok, path, prefix, context)
    offsets = [1]
    skipped = 0
    open(prefix * ".bin", "w") do tokens
        open(prefix * ".mask", "w") do masks
            for (number, line) in enumerate(eachline(path))
                isempty(strip(line)) && continue
                ids, mask = try
                    conversation(tok, JSON.parse(line)["messages"])
                catch e
                    e isa InterruptException && rethrow()
                    error("$path, строка $number — $(sprint(showerror, e))")
                end
                if length(ids) > context + 1
                    skipped += 1
                    continue
                end
                write(tokens, UInt16.(ids))
                write(masks, mask)
                push!(offsets, last(offsets) + length(ids))
            end
        end
    end
    println(basename(path), " — ", length(offsets)-1, " диалогов, пропущено длинных: ", skipped)
    length(offsets) > 1 || error("Нет подходящих диалогов в $path")
    serialize(prefix * ".idx", offsets)
end

function prepare(source, dir, config=Config())
    ispath(dir) && error("Каталог $dir уже существует. Укажи новый каталог запуска.")
    mkpath(dirname(abspath(dir)))
    tmp = mktempdir(dirname(abspath(dir)))
    tok = open(joinpath(source, "train.txt")) do io
        fit_tokenizer(eachline(io), config.vocab)
    end
    println("Словарь BPE — ", length(tok), " из ", config.vocab)
    for split in ("train", "val")
        for (ext, stage, build) in (("txt", "pretrain", prepare_text), ("jsonl", "sft", prepare_chat))
            path = joinpath(source, "$split.$ext")
            build(tok, path, joinpath(tmp, "$stage-$split"), config.context)
        end
    end
    serialize(joinpath(tmp, "data.jls"), (; config, tok))
    mv(tmp, dir)
end

struct TextData
    ids::Vector{UInt16}
end

struct ChatData
    ids::Vector{UInt16}
    mask::Vector{Bool}
    offsets::Vector{Int}
end

function dataset(dir, stage, split)
    prefix = joinpath(dir, "$stage-$split")
    ids = Mmap.mmap(prefix * ".bin", Vector{UInt16})
    stage == "pretrain" && return TextData(ids)
    mask = Mmap.mmap(prefix * ".mask", Vector{Bool})
    ChatData(ids, mask, deserialize(prefix * ".idx"))
end

function batch(rng, data::TextData, B, T)
    batch(data, rand(rng, 1:length(data.ids)-T, B), T)
end

function batch(data::TextData, starts, T)
    B = length(starts)
    ids = Matrix{Int}(undef, T+1, B)
    for (j, i) in enumerate(starts)
        ids[:, j] .= view(data.ids, i:i+T)
    end
    ids[1:end-1, :], ids[2:end, :], ones(Float32, T, B)
end

function batch(rng, data::ChatData, B, context)
    batch(data, rand(rng, 1:length(data.offsets)-1, B), context)
end

function batch(data::ChatData, rows, context)
    starts = data.offsets
    B = length(rows)
    T = maximum(starts[i+1] - starts[i] for i in rows)
    T <= context + 1 || error("Длина диалога превышает контекст модели")
    T = min(context, 32 * cld(T - 1, 32)) + 1
    ids = fill(PAD, T, B)
    mask = zeros(Float32, T, B)

    for (j, i) in enumerate(rows)
        r = starts[i]:starts[i+1]-1
        ids[1:length(r), j] .= view(data.ids, r)
        mask[1:length(r), j] .= view(data.mask, r)
    end
    ids[1:end-1, :], ids[2:end, :], mask[2:end, :]
end

function epoch_batches(data::TextData, B, T, seed)
    last_start = length(data.ids) - T
    starts = collect(1:T:last_start)
    last(starts) == last_start || push!(starts, last_start)
    shuffle!(Xoshiro(seed), starts)
    collect(Iterators.partition(starts, B))
end

function epoch_batches(data::ChatData, B, context, seed)
    rng = Xoshiro(seed)
    lengths = diff(data.offsets)
    rows = randperm(rng, length(lengths))
    sort!(rows; by=i -> lengths[i])
    shuffle!(rng, collect(Iterators.partition(rows, B)))
end
