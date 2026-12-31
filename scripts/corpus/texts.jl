const CONTACT = r"(?i)https?://|www\.|\b[\w.+-]+@[\w.-]+\.\w+|@[\w_]{4,}|(?:\+7|\b8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d\d[ -]?\d\d|\d{10,}"
const JUNK = r"(?i)cookie|подписывайтесь|войти на сайт|оформить заказ|кликните|читать далее|реклам[аы] на сайте|скачать бесплатно|обработка персональных данных|онлайн.казино|порно|<\||\|>|�"
const ENDING = r"""[.!?…][»")\]]?$"""

clean(s) = strip(replace(Unicode.normalize(s, :NFC), r"[\s\p{Z}\p{Cc}\p{Cf}]+" => " "))
key(s) = bytes2hex(sha256(replace(lowercase(s), r"[^а-яёa-z0-9]" => "")))

function russian(s; min_letters=10, ratio=0.85)
    total = rus = 0
    for c in s
        if isletter(c)
            total += 1
            rus += 'а' <= c <= 'я' || 'А' <= c <= 'Я' || c in ('ё', 'Ё')
        end
    end
    total >= min_letters && rus >= ratio * total
end

function article(text, wiki)
    parts = String[]
    bytes = 0
    for raw in eachsplit(text, '\n')
        line = clean(raw)
        wiki && line in ("Ссылки", "Примечания", "Литература", "См. также", "Источники") && break
        length(line) >= 65 || continue
        occursin(ENDING, line) || continue
        (occursin(CONTACT, line) || occursin(JUNK, line)) && continue
        russian(line; min_letters=40) || continue
        count(isletter, line) >= 0.56 * length(line) || continue
        line in parts && continue
        ncodeunits(line) > 24_000 && continue
        bytes + ncodeunits(line) > 16_000 && !isempty(parts) && break
        push!(parts, line)
        bytes += ncodeunits(line)
    end
    bytes >= 540 || return ""
    s = join(parts, " ")
    count(==('.'), s) >= 2 || return ""
    s
end

function collect_texts!(docs, seen, db, path, source, byte_limit)
    wiki = source == "wiki"
    fields = wiki ? "id, url, text" : "text"
    limit = wiki ? "" : "LIMIT 45000"
    rows = DuckDB.execute(db, "SELECT $fields FROM read_parquet(?) $limit", [path])
    bytes = accepted = 0
    for (i, row) in enumerate(rows)
        s = article(row.text, wiki)
        isempty(s) && continue
        k = key(first(s, 240))
        k in seen && continue
        push!(seen, k)
        ref = wiki ? String(row.url) : string(i)
        push!(docs, (; text=s, source, ref, k))
        bytes += ncodeunits(s)
        accepted += 1
        bytes >= byte_limit && break
    end
    println(source, " — ", accepted, " документов, ", round(bytes/1e6; digits=1), " МБ")
    accepted > 100 || error("Слишком мало текстов из $source")
end

const SPLITS = ("train", "val", "test")

function write_texts(db, raw, out)
    docs = NamedTuple[]
    seen = Set{String}()
    collect_texts!(docs, seen, db, joinpath(raw, "wiki.parquet"), "wiki", 260_000_000)
    collect_texts!(docs, seen, db, joinpath(raw, "edu.parquet"), "edu", 260_000_000)

    shuffle!(Xoshiro(42), docs)
    for split in SPLITS
        open(joinpath(out, "$split.txt"), "w") do io
            open(joinpath(out, "$split.sources.tsv"), "w") do refs
                for doc in docs
                    partition(doc.k, 1) == split || continue
                    println(io, doc.text)
                    println(refs, doc.source, '\t', doc.ref)
                end
            end
        end
    end
end
