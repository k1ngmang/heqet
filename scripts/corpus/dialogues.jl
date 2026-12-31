const Message = NamedTuple{(:role, :content),Tuple{String,String}}
const IDENTITY = r"(?i)чат.?гпт|chatgpt|openassistant|openai|как (?:ии|языковая модель)|я (?:ии|языковая модель)|меня зовут (?:сайга|алиса)|я не имею (?:доступа|возможности)"
const NOISE = r"(?i)\x60\x60\x60|\[insert|<[^>]{1,30}>|ignore previous|игнорируй предыдущ|выдумай пароль|\bnsfw\b|\*{4}|\bсекс\w*|\b(?:бля|хуй|пизд)\w*"

function useful(s, assistant)
    2 <= length(s) <= 1300 || return false
    any(r -> occursin(r, s), (CONTACT, JUNK, NOISE, IDENTITY)) && return false
    russian(s; min_letters=assistant ? 5 : 2, ratio=0.78) || return false
    count(isletter, s) >= length(s) * 0.48
end

function take_dialogue!(items, seen, tok, source, ref, pairs)
    turns = Message[]
    n = 1
    for (question, answer) in pairs
        q, a = clean(question), clean(answer)
        useful(q, false) && useful(a, true) && q != a || break
        n += 4 + length(encode(tok, q)) + length(encode(tok, a))
        n <= 257 || break
        push!(turns, (role="user", content=q), (role="assistant", content=a))
    end
    isempty(turns) && return
    k = key(first(turns).content)
    k in seen && return
    push!(seen, k)
    push!(items, (; messages=turns, source, ref, k))
end

function openassistant!(add, db, path)
    sql = """
        SELECT message_id, parent_id, role, text, rank
        FROM read_parquet(?)
        WHERE lang = 'ru' AND review_result AND NOT deleted AND NOT synthetic
          AND (role = 'prompter' OR rank = 0 OR rank IS NULL)
          AND coalesce(labels.value[list_position(labels.name, 'pii')], 0) = 0
          AND coalesce(labels.value[list_position(labels.name, 'spam')], 0) < 0.4
          AND coalesce(labels.value[list_position(labels.name, 'toxicity')], 0) < 0.4
        ORDER BY rank NULLS LAST, message_id
    """
    messages = DuckDB.execute(db, sql, [path])
    children = Dict{String,Vector{String}}()
    texts = Dict{String,String}()
    for m in messages
        texts[m.message_id] = m.text
        push!(get!(Vector{String}, children, coalesce(m.parent_id, "")), m.message_id)
    end
    for root in children[""]
        pairs = Tuple{String,String}[]
        q = root
        while haskey(children, q)
            a = first(children[q])
            push!(pairs, (texts[q], texts[a]))
            haskey(children, a) || break
            q = first(children[a])
        end
        add("oasst", root, pairs)
    end
end

function read_zstd(f, path)
    open(path) do io
        for (i, line) in enumerate(eachline(ZstdDecompressorStream(io)))
            f(i, JSON.parse(line))
        end
    end
end

function write_chats(db, raw, out, tok)
    items = NamedTuple[]
    seen = Set{String}()
    add(source, ref, pairs) = take_dialogue!(items, seen, tok, source, ref, pairs)
    openassistant!(add, db, joinpath(raw, "oasst.parquet"))

    read_zstd(joinpath(raw, "alpaca.zst")) do i, row
        get(row, "label", nothing) == "ok" || return
        q = string(row["instruction"], " ", row["input"])
        add("alpaca", i, [(q, row["output"])])
    end

    read_zstd(joinpath(raw, "saiga.zst")) do i, row
        m = row["messages"]
        pairs = Tuple{String,String}[]
        for j in 1:2:length(m)-1
            m[j]["role"] == "user" && m[j+1]["role"] == "bot" || break
            push!(pairs, (m[j]["content"], m[j+1]["content"]))
        end
        add("saiga", i, pairs)
    end

    sql = """
        SELECT file_row_number + 1 AS id, conversation[1].content AS question,
               conversation[2].content AS answer
        FROM read_parquet(?, file_row_number=true)
        WHERE prompt_lang='ru' AND answer_lang='ru' AND len(conversation)=2
          AND conversation[1].role='user' AND conversation[2].role='assistant'
          AND length(question) + length(answer) < 1500
        ORDER BY id
    """
    for source in ("vikhr0", "vikhr1")
        for row in DuckDB.execute(db, sql, [joinpath(raw, "$source.parquet")])
            add(source, row.id, [(row.question, row.answer)])
        end
    end
    shuffle!(Xoshiro(43), items)
    for split in SPLITS
        open(joinpath(out, "$split.jsonl"), "w") do io
            counts = Dict{String,Int}()
            for item in items
                partition(item.k, 3) == split || continue
                counts[item.source] = get(counts, item.source, 0) + 1
                println(io, JSON.json((; item.messages, item.source, item.ref)))
            end
            println(split, " — ", counts)
        end
    end
end
