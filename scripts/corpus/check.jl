using Heqet, JSON, Serialization, SHA, Unicode, Random
include("texts.jl")

function check_texts(folder, run, split, tok, seen)
    path = joinpath(folder, "$split.txt")
    refs = readlines(joinpath(folder, "$split.sources.tsv"))
    sources = Dict{String,Int}()
    n = test_tokens = 0
    for line in eachline(path)
        n += 1
        @assert isvalid(line) && !isempty(strip(line))
        k = key(first(line, 240))
        @assert !(k in seen)
        push!(seen, k)
        name = first(eachsplit(refs[n], '\t'))
        sources[name] = get(sources, name, 0) + 1
        if split == "test" || n % 1000 == 1
            ids = encode(tok, line)
            @assert decode(tok, ids) == line
            test_tokens += length(ids) + 2
        end
    end
    @assert n == length(refs)
    if split == "test"
        tokens = test_tokens
    else
        data = Heqet.dataset(run, "pretrain", split)
        @assert count(==(Heqet.BOS), data.ids) == n == count(==(Heqet.EOT), data.ids)
        @assert all(x -> 1 <= x <= length(tok), data.ids)
        tokens = length(data.ids)
    end
    (; documents=n, tokens, sources)
end

function check_chat(folder, run, split, tok, context, seen)
    data = split == "test" ? nothing : Heqet.dataset(run, "sft", split)
    sources = Dict{String,Int}()
    n = targets = tokens = multi = answers = longest = 0
    for line in eachline(joinpath(folder, "$split.jsonl"))
        row = JSON.parse(line)
        messages = row["messages"]
        k = key(first(messages)["content"])
        @assert !(k in seen)
        push!(seen, k)
        ids, mask = Heqet.conversation(tok, messages)
        @assert length(ids) <= context + 1 && any(mask)
        n += 1
        longest = max(longest, length(ids))
        answers += length(messages) ÷ 2
        multi += length(messages) > 2
        sources[row["source"]] = get(sources, row["source"], 0) + 1
        if !isnothing(data)
            r = data.offsets[n]:data.offsets[n+1]-1
            @assert view(data.ids, r) == ids && view(data.mask, r) == mask
        end
        tokens += length(ids)
        targets += count(mask)
    end
    @assert isnothing(data) || length(data.offsets) == n+1
    (; dialogues=n, answers, multi, longest, tokens, targets, sources)
end

function check(folder, run)
    (; tok, config) = deserialize(joinpath(run, "data.jls"))
    @assert config == Config()
    documents, questions = Set{String}(), Set{String}()
    stats = Dict{String,Any}("vocab" => length(tok), "context" => config.context)
    for split in SPLITS
        text = check_texts(folder, run, split, tok, documents)
        chat = check_chat(folder, run, split, tok, config.context, questions)
        stats[split] = (; text, chat)
        println(split, " ", stats[split])
    end
    open(joinpath(folder, "stats.json"), "w") do io
        JSON.print(io, stats, 2)
        println(io)
    end
end

length(ARGS) == 2 || error("Укажи каталог корпуса и каталог запуска")
check(ARGS...)
