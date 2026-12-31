function prompt(tok, text, history, system, budget)
    prefix = isempty(system) ? [BOS] : [BOS; message(tok, SYSTEM, system)]
    suffix = [message(tok, USER, text); ASSISTANT]
    available = budget - length(prefix) - length(suffix)
    available >= 0 || throw(ArgumentError("Слишком длинный запрос. Сократи текст или лимит ответа."))

    for (question, answer) in Iterators.reverse(history)
        turn = [message(tok, USER, question); message(tok, ASSISTANT, answer)]
        length(turn) > available && break
        prepend!(suffix, turn)
        available -= length(turn)
    end
    [prefix; suffix]
end

function past_replies(ids)
    replies = Vector{Int}[]
    for i in findall(==(ASSISTANT), ids)
        stop = findnext(==(EOT), ids, i + 1)
        isnothing(stop) || push!(replies, ids[i+1:stop-1])
    end
    replies
end

function penalize_continuations!(scores, tokens, a, b, penalty)
    for i in 3:length(tokens)
        if tokens[i-2] == a && tokens[i-1] == b
            scores[tokens[i]] -= penalty
        end
    end
end

function discourage_repeats!(scores, answer, previous)
    if isempty(answer)
        for turn in previous
            isempty(turn) || (scores[first(turn)] -= 2f0)
        end
        return
    end

    for (i, id) in enumerate(answer)
        scores[id] -= i > length(answer) - 3 ? 2f0 : 0.6f0
    end
    length(answer) < 2 && return

    a, b = answer[end-1], answer[end]
    a == b && (scores[b] = -Inf32)
    penalize_continuations!(scores, answer, a, b, Inf32)
    for turn in previous
        penalize_continuations!(scores, turn, a, b, 3f0)
    end
end

function sentence_ended(tok, answer)
    isempty(answer) && return false
    Char(last(tok.bytes[last(answer)])) in ('.', '!', '?') || return false
    text = decode(tok, answer)
    length(text) > 1 && isletter(text[prevind(text, lastindex(text))])
end

function sample_token(rng, logits, vocab, temperature, top_k)
    scores = logits[EOT:vocab]
    temperature == 0 && return argmax(scores) + EOT - 1
    k = min(top_k, length(scores))
    candidates = partialsortperm(scores, 1:k; rev=true)
    p = NNlib.softmax(scores[candidates] ./ Float32(temperature))
    i = min(k, searchsortedfirst(cumsum(p), rand(rng, Float32)))
    candidates[i] + EOT - 1
end

function reply(model, tok, text; history=Tuple{String, String}[], system="",
               limit=64, temperature=0.0, top_k=30, avoid_repeats=true,
               rng=Random.default_rng())
    isempty(strip(text)) && throw(ArgumentError("Пустой запрос"))
    limit > 0 && temperature >= 0 && top_k > 0 || throw(ArgumentError("Проверь настройки генерации"))
    ids = prompt(tok, text, history, system, model.config.context - limit)
    previous = past_replies(ids)
    cache = caches(model.config)
    answer = Int[]
    for _ in 1:limit
        scores = vec(model(reshape(ids, :, 1); cache))
        if avoid_repeats
            discourage_repeats!(scores, answer, previous)
            sentence_ended(tok, answer) && (scores[EOT] += 2f0)
        end
        id = sample_token(rng, scores, length(tok), temperature, top_k)
        id == EOT && break
        push!(answer, id)
        ids = [id]
    end
    raw = decode(tok, answer)
    join(isvalid(c) && (isprint(c) || c == '\n') ? c : '�' for c in raw)
end

function chat(model, tok; kwargs...)
    history = Tuple{String, String}[]
    println("Heqet   /reset — очистить историю   /exit — выйти")
    while true
        print("Вы › ")
        flush(stdout)
        eof(stdin) && break
        text = strip(readline())
        text == "/exit" && break
        if text == "/reset"
            empty!(history)
            println("История очищена.")
            continue
        end
        isempty(text) && continue
        answer = try
            reply(model, tok, text; history, kwargs...)
        catch e
            e isa ArgumentError || rethrow()
            println(e.msg)
            continue
        end
        println("Heqet › ", isempty(answer) ? "[пустой ответ]" : answer)
        isempty(answer) || push!(history, (text, answer))
    end
end
