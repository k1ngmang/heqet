using DuckDB, CodecZstd, JSON, Unicode, SHA, Random
include("../../src/tokenizer.jl")
include("texts.jl")
include("dialogues.jl")

function partition(k, pct)
    bucket = parse(UInt32, k[1:8]; base=16) % 100
    bucket < pct && return "test"
    bucket < 2pct && return "val"
    "train"
end

function build(raw, destination)
    ispath(destination) && error("Укажи новый каталог для данных")
    mkpath(dirname(abspath(destination)))
    out = mktempdir(dirname(abspath(destination)))
    db = DuckDB.DB()
    DuckDB.execute(db, "SET threads=1")
    DuckDB.execute(db, "SET disable_parquet_prefetching=true")
    write_texts(db, raw, out)
    flush(stdout)
    tok = open(joinpath(out, "train.txt")) do io
        fit_tokenizer(eachline(io), 8192)
    end
    println("Словарь Heqet — ", length(tok))
    write_chats(db, raw, out, tok)
    mv(out, destination)
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(ARGS) == 2 || error("Укажи каталог источников и новый каталог корпуса")
    build(ARGS...)
end
