using Test, Random, LinearAlgebra, Serialization
using Heqet
import Flux, NNlib, TOML

Random.seed!(123)
BLAS.set_num_threads(1)

@testset "Байтовый BPE" begin
    text = "Привет!\n  Привет! 12345 🐸"
    tok = fit_tokenizer([text, text], 300)
    @test length(tok) > Heqet.BASE_VOCAB
    @test length(encode(tok, text)) < ncodeunits(text)
    for s in ("", text, "中文 é ё", "\n\t  0", "<|assistant|>", repeat("а", 200))
        ids = encode(tok, s)
        @test decode(tok, ids) == s
        @test all(>(Heqet.EOT), ids)
    end
    @test fit_tokenizer([text, text], 300).rank == tok.rank
end

@testset "Роли и маска ответа" begin
    tok = Tokenizer()
    msg(role, content) = Dict("role" => role, "content" => content)
    rows = [msg("system", "S"), msg("user", "Q"), msg("assistant", "A")]
    ids, mask = Heqet.conversation(tok, rows)
    @test ids[mask] == [encode(tok, "A"); Heqet.EOT]
    @test ids[1:end-2] == Heqet.prompt(tok, "Q", [], "S", 30)
    @test_throws ErrorException Heqet.conversation(tok, rows[1:2])
    @test_throws ErrorException Heqet.conversation(tok, reverse(rows))
    @test_throws ArgumentError Heqet.prompt(tok, "Q", [], "S", 4)
    history = [("a", "b"), ("c", "d")]
    @test Heqet.prompt(tok, "Q", history, "S", 14) ==
          Heqet.prompt(tok, "Q", history[2:2], "S", 20)

    logits = reshape(Float32[10, -10, 1, 1], 2, 2, 1)
    @test Heqet.cross_entropy(logits, [2, 1], [0, 1]) ≈ log(2)
end

@testset "Повторы при генерации" begin
    tok = Tokenizer()
    history = [("abc", "xyz"), ("foo", "bar")]
    ids = Heqet.prompt(tok, "abc", history, "system", 100)
    previous = Heqet.past_replies(ids)
    @test decode.(Ref(tok), previous) == ["xyz", "bar"]
    @test isempty(Heqet.past_replies(Heqet.prompt(tok, "abc", [], "", 100)))

    function scores(text)
        logits = zeros(Float32, length(tok))
        Heqet.discourage_repeats!(logits, encode(tok, text), previous)
        logits
    end
    id(c) = only(encode(tok, c))
    @test scores("")[id("x")] < 0
    @test scores("xy")[id("z")] < 0
    @test scores("ab")[id("c")] == 0
    @test scores("xyzxy")[id("z")] == -Inf32
    @test scores("**")[id("*")] == -Inf32
    @test scores("xyzxy")[Heqet.EOT] == 0
    @test Heqet.sentence_ended(tok, encode(tok, "Привет!"))
    @test !Heqet.sentence_ended(tok, encode(tok, "1."))
    @test !Heqet.sentence_ended(tok, Int[])
end

function reference(a, x, c)
    D, T, B = size(x)
    d = D ÷ c.heads
    pos = Heqet.positions(c, T, 0)
    heads(W) = reshape(Heqet.project(W, x), d, :, T, B)
    Q = Heqet.rope(heads(a.Wq), pos)
    K = Heqet.rope(heads(a.Wk), pos)
    V = heads(a.Wv)
    out = similar(Q)
    for b in 1:B, i in 1:c.heads, t in 1:T
        j = cld(i, c.heads ÷ c.kv_heads)
        score = K[:, j, 1:t, b]' * Q[:, i, t, b] / sqrt(Float32(d))
        out[:, i, t, b] = V[:, j, 1:t, b] * NNlib.softmax(score)
    end
    Heqet.project(a.Wo, reshape(out, D, T, B))
end

@testset "Размер модели в heqet.toml" begin
    profile(size) = Heqet.model_config(TOML.parse("[model]\nsize = \"$size\"")["model"])
    @test Heqet.model_config(Dict()) == profile("5M") == Config()
    large = profile("16M")
    @test sum(length, Flux.trainables(Transformer(large))) == 16_128_384
    @test (large.vocab, large.context) == (Config().vocab, Config().context)
    @test_throws ErrorException profile("17M")
    @test_throws ErrorException Heqet.model_config(Dict("szie" => "16M"))
end

@testset "Heqet" begin
    @test sum(length, Flux.trainables(Transformer(Config()))) == 5_048_576
    @test_throws ErrorException Transformer(Config(heads=3))
    @test_throws ErrorException Transformer(Config(kv_heads=3))
    c = Config(dim=32, hidden=64, layers=2, vocab=300, context=32)
    model = Transformer(c)
    x = randn(Float32, c.dim, 8, 3)
    a = model.blocks[1].attention
    @test a(x, c, Heqet.positions(c, 8, 0), nothing) ≈ reference(a, x, c)

    ids = rand(1:c.vocab, 12, 3)
    scores = model(ids)
    @test size(scores) == (c.vocab, 12, 3)
    @test scores[:, 1:6, :] ≈ model(ids[1:6, :])
    @test scores[:, :, 2:2] ≈ model(ids[:, 2:2])
    cache = Heqet.caches(c)
    @test model(ids[1:4, 1:1]; cache) ≈ scores[:, 4:4, 1:1]
    for i in 5:12
        @test model(ids[i:i, 1:1]; cache) ≈ scores[:, i:i, 1:1] rtol=1e-5
    end
    @test_throws ErrorException model(ones(Int, c.context+1, 1))
end

@testset "Подготовка, обучение, восстановление, генерация" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "run")
        source = joinpath(@__DIR__, "..", "data", "example")
        cfg = Config(dim=16, hidden=32, layers=1, vocab=700, context=128)
        prepare(source, dir, cfg)
        @test_throws ErrorException prepare(source, dir, cfg)
        data = Heqet.dataset(dir, "sft", "train")
        x, y, mask = Heqet.batch(Xoshiro(1), data, 6, cfg.context)
        @test all(mask[y .== Heqet.PAD] .== 0)
        @test all(sum(mask; dims=1) .> 0)

        spec = (; steps=2, batch_size=2, lr=0.001, every=1, warmup=1)
        for stage in ("pretrain", "sft")
            path = train(dir, stage; spec...)
            model, tok = load_model(path)
            @test model.config == cfg
            @test all(isfinite, model(x))
            @test isfile(joinpath(dir, "$stage-best.jls"))
            @test deserialize(joinpath(dir, "$stage-resume.jls")).step == 2
            @test train(dir, stage; spec...) == path
            @test_throws ErrorException train(dir, stage; spec..., steps=3)
            @test isvalid(reply(model, tok, "Привет"; limit=4, temperature=0.7))
        end
    end
end

@testset "Продолжение после одного шага" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "run")
        cfg = Config(dim=16, hidden=32, layers=1, vocab=700, context=128)
        prepare(joinpath(@__DIR__, "..", "data", "example"), dir, cfg)
        spec = (; steps=2, batch_size=2, lr=0.001, warmup=1, every=1, decay=0.0, seed=42)
        path = train(dir, "pretrain"; spec...)
        baseline, _ = load_model(path)

        state = Heqet.initialize(dir, "pretrain", spec)
        data = Heqet.dataset(dir, "pretrain", "train")
        examples = Heqet.batch(state.rng, data, spec.batch_size, cfg.context)
        Heqet.update!(state.model, state.opt, examples)
        serialize(joinpath(dir, "pretrain-resume.jls"), (; state..., step=1))
        resumed, _ = load_model(train(dir, "pretrain"; spec...))
        @test Flux.trainables(resumed) == Flux.trainables(baseline)
        datafile = joinpath(dir, "data.jls")
        serialize(datafile, (; config=Config(), tok=deserialize(datafile).tok))
        @test_throws ErrorException train(dir, "pretrain"; spec...)
    end
end

@testset "Полный проход по корпусу" begin
    text = Heqet.TextData(UInt16.(1:52))
    order = Heqet.epoch_batches(text, 3, 8, 42)
    @test order == Heqet.epoch_batches(text, 3, 8, 42)
    targets = [vec(Heqet.batch(text, rows, 8)[2]) for rows in order]
    @test sort(unique(vcat(targets...))) == collect(2:52)

    mktempdir() do tmp
        dir = joinpath(tmp, "run")
        cfg = Config(dim=16, hidden=32, layers=1, vocab=700, context=128)
        prepare(joinpath(@__DIR__, "..", "data", "example"), dir, cfg)
        data = Heqet.dataset(dir, "sft", "train")
        groups = Heqet.epoch_batches(data, 3, cfg.context, 42)
        @test sort(vcat(groups...)) == collect(1:length(data.offsets)-1)
        @test sum(sum(Heqet.batch(data, rows, cfg.context)[3]) for rows in groups) == sum(data.mask)

        options = (; steps="epoch", batch_size=2, lr=0.001, every=5, warmup=1)
        baseline, _ = load_model(train(dir, "pretrain"; options...))
        rm(joinpath(dir, "pretrain.jls"))
        rm(joinpath(dir, "pretrain-resume.jls"))
        @test isnothing(train(dir, "pretrain"; options..., stop_after=1))
        @test !isfile(joinpath(dir, "pretrain.jls"))
        @test deserialize(joinpath(dir, "pretrain-resume.jls")).step == 1
        resumed, _ = load_model(train(dir, "pretrain"; options...))
        @test Flux.trainables(resumed) == Flux.trainables(baseline)
    end
end

@testset "Продолжение SFT в середине второй эпохи" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "run")
        cfg = Config(dim=16, hidden=32, layers=1, vocab=700, context=128)
        prepare(joinpath(@__DIR__, "..", "data", "example"), dir, cfg)
        train(dir, "pretrain"; steps=1, batch_size=2, lr=0.001, every=1, warmup=1)
        copydir = joinpath(tmp, "copy")
        cp(dir, copydir)

        options = (; steps="epoch", epochs=3, batch_size=8, lr=0.001, every=5, warmup=1)
        baseline, _ = load_model(train(dir, "sft"; options...))
        @test isnothing(train(copydir, "sft"; options..., stop_after=7))
        @test deserialize(joinpath(copydir, "sft-resume.jls")).step == 7
        @test_throws ErrorException train(copydir, "sft"; options..., epochs=2)
        resumed, _ = load_model(train(copydir, "sft"; options...))
        @test deserialize(joinpath(copydir, "sft-resume.jls")).step == 15
        @test Flux.trainables(baseline) == Flux.trainables(resumed)
    end
end
