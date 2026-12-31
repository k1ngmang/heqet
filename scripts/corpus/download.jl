using Downloads, TOML, SHA

function fetch(dir, file)
    path = joinpath(dir, file["name"])
    n = file["bytes"]
    headers = Pair{String,String}[]
    if haskey(file, "start")
        start = file["start"]
        push!(headers, "Range" => "bytes=$start-$(start+n-1)")
    end

    tmp = isfile(path) ? path : path * ".part"
    if !isfile(path)
        println("Загрузка ", file["name"])
        Downloads.download(file["url"], tmp; headers)
    end
    filesize(tmp) == n && bytes2hex(open(sha256, tmp)) == file["sha256"] ||
        error("Размер или контрольная сумма не совпала: $tmp")
    tmp == path || mv(tmp, path)
end

function download_sources(dir)
    mkpath(dir)
    files = TOML.parsefile(joinpath(@__DIR__, "sources.toml"))["files"]
    for file in files
        fetch(dir, file)
    end

    tail = only(filter(f -> f["name"] == "edu.tail", files))
    open(joinpath(dir, "edu.parquet"), "w") do io
        for name in ("edu.head", "edu.tail")
            name == "edu.tail" && seek(io, tail["start"])
            open(joinpath(dir, name)) do input
                write(io, input)
            end
        end
    end
end

length(ARGS) == 1 || error("Укажи каталог для исходных файлов")
download_sources(only(ARGS))
