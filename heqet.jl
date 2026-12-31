using Heqet, LinearAlgebra, TOML, Serialization
using FileWatching.Pidfile
import Flux

if Sys.isapple()
    import AppleAccelerate
    if !isempty(ARGS) && first(ARGS) in ("train", "train-ru", "pretrain", "sft")
        import Metal
    end
end

const HELP = """
    julia --project=. heqet.jl demo
    julia --project=. heqet.jl prepare КОРПУС ЗАПУСК
    julia --project=. heqet.jl train-ru [ЧИСЛО_ШАГОВ]
    julia --project=. heqet.jl train ЗАПУСК [ЧИСЛО_ШАГОВ]
    julia --project=. heqet.jl pretrain ЗАПУСК
    julia --project=. heqet.jl sft ЗАПУСК
    julia --project=. heqet.jl chat [ВЕСА] [ВОПРОС]
    """

function selected_model()
    settings = TOML.parsefile(joinpath(@__DIR__, "heqet.toml"))
    Heqet.model_config(get(settings, "model", Dict()))
end

function run_stage(dir, stage; demo=false, stop_after=nothing)
    file = joinpath(dir, "heqet.toml")
    config = TOML.parsefile(isfile(file) ? file : joinpath(@__DIR__, "heqet.toml"))
    options = demo ? config["demo"][stage] : config[stage]
    device = !demo && Sys.isapple() && Metal.functional() ? Flux.gpu_device() : Flux.cpu_device()
    train(dir, stage; device, stop_after, (Symbol(k) => v for (k,v) in options)...)
end

function run_training(dir, command, limit)
    locked = trymkpidlock(joinpath(dir, "train.pid"); stale_age=10) do
        stages = command == "train" ? ("pretrain", "sft") : (command,)
        for stage in stages
            path = run_stage(dir, stage; stop_after=limit)
            isnothing(path) && return println("Пауза. Повторный запуск продолжит обучение.")
            println("Сохранено в ", path)
            isnothing(limit) || return
        end
    end
    locked === false && error("Обучение уже запущено в $dir")
end

function main(args)
    BLAS.set_num_threads(parse(Int, get(ENV, "HEQET_BLAS_THREADS", "1")))
    isempty(args) && return print(HELP)
    command = first(args)
    if command == "demo" && length(args) == 1
        dir = joinpath(@__DIR__, "runs", "demo")
        isdir(dir) || prepare(joinpath(@__DIR__, "data", "example"), dir)
        run_stage(dir, "pretrain"; demo=true)
        path = run_stage(dir, "sft"; demo=true)
        chat(load_model(path)...)
    elseif command == "prepare" && length(args) == 3
        prepare(args[2], args[3], selected_model())
    elseif command == "train-ru" && length(args) <= 2
        limit = length(args) == 2 ? parse(Int, args[2]) : nothing
        config = selected_model()
        dir = joinpath(@__DIR__, "runs", config == Config() ? "ru" : "ru-16m")
        if !ispath(dir)
            prepare(joinpath(@__DIR__, "data", "ru"), dir, config)
        end
        deserialize(joinpath(dir, "data.jls")).config == config ||
            error("Архитектура в $dir не совпадает с выбранной в heqet.toml")
        run_training(dir, "train", limit)
    elseif command == "train" && length(args) in (2, 3)
        limit = length(args) == 3 ? parse(Int, args[3]) : nothing
        run_training(args[2], command, limit)
    elseif command in ("pretrain", "sft") && length(args) == 2
        run_training(args[2], command, nothing)
    elseif command == "chat" && length(args) <= 3
        path = length(args) >= 2 ? args[2] : joinpath(@__DIR__, "weights", "heqet.jls")
        model, tok = load_model(path)
        if length(args) == 3
            println(reply(model, tok, args[3]))
        else
            chat(model, tok)
        end
    else
        error(HELP)
    end
end

main(ARGS)
