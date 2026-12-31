Base.@kwdef struct Config
    vocab::Int = 8192
    context::Int = 256
    dim::Int = 256
    layers::Int = 4
    heads::Int = 4
    kv_heads::Int = 2
    hidden::Int = 704
    θ::Float32 = 10000f0
end

function model_config(options)
    all(==("size"), keys(options)) || error("В [model] поддерживается только size")
    size = get(options, "size", "5M")
    size == "5M" && return Config()
    size == "16M" && return Config(dim=384, layers=8, heads=6, kv_heads=3, hidden=1024)
    error("Неизвестный размер модели $size. Выбери 5M или 16M.")
end

struct Attention{M}
    Wq::M
    Wk::M
    Wv::M
    Wo::M
end

struct SwiGLU{M}
    gate::M
    up::M
    down::M
end

struct Block{A, F, V}
    attention::A
    ffn::F
    γ₁::V
    γ₂::V
end

struct Transformer{M, L, V}
    config::Config
    E::M
    blocks::L
    γ::V
end

Flux.@layer Transformer trainable=(E, blocks, γ)
Flux.@layer Block
Flux.@layer Attention
Flux.@layer SwiGLU

function Transformer(c::Config)
    all(>(0), (c.dim, c.hidden, c.heads, c.kv_heads, c.layers, c.context, c.vocab, c.θ)) ||
        error("Размерности модели должны быть положительными")
    c.dim % (2 * c.heads) == 0 || error("Ширина головы должна быть чётной")
    c.heads % c.kv_heads == 0 || error("Число голов Q должно делиться на число голов KV")

    D, H = c.dim, c.hidden
    K = D ÷ c.heads * c.kv_heads
    W(out, input) = 0.02f0 .* randn(Float32, out, input)
    residual(out, input) = W(out, input) ./ sqrt(2f0 * c.layers)

    blocks = map(1:c.layers) do _
        attention = Attention(W(D, D), W(K, D), W(K, D), residual(D, D))
        ffn = SwiGLU(W(H, D), W(H, D), residual(D, H))
        Block(attention, ffn, ones(Float32, D), ones(Float32, D))
    end
    Transformer(c, W(D, c.vocab), blocks, ones(Float32, D))
end

function project(W, x)
    D, T, B = size(x)
    reshape(W * reshape(x, D, :), size(W, 1), T, B)
end

rmsnorm(x, γ) = γ .* x ./ sqrt.(sum(abs2, x; dims=1) ./ size(x, 1) .+ 1f-5)

function (f::SwiGLU)(x)
    project(f.down, NNlib.swish.(project(f.gate, x)) .* project(f.up, x))
end

function positions(c, T, offset)
    d = c.dim ÷ c.heads
    t = offset .+ (0:T-1)
    ω = c.θ .^ (-Float32.(0:2:d-2) ./ d)
    angles = reshape(ω * Float32.(t)', d ÷ 2, 1, T, 1)
    mask = ifelse.((0:offset+T-1) .<= t', 0f0, -Inf32)
    (; cos=cos.(angles), sin=sin.(angles), mask)
end

function rope(x, pos)
    half = size(x, 1) ÷ 2
    a, b = x[1:half, :, :, :], x[half+1:end, :, :, :]
    vcat(a .* pos.cos .- b .* pos.sin, a .* pos.sin .+ b .* pos.cos)
end

mutable struct KVCache
    K::Array{Float32, 3}
    V::Array{Float32, 3}
end

function caches(c::Config)
    empty_kv() = zeros(Float32, c.dim ÷ c.heads, 0, c.kv_heads)
    [KVCache(empty_kv(), empty_kv()) for _ in 1:c.layers]
end

function (a::Attention)(x, c, pos, cache)
    D, T, B = size(x)
    d = D ÷ c.heads
    groups = c.heads ÷ c.kv_heads

    heads(W) = reshape(project(W, x), d, :, T, B)
    columns(y) = reshape(permutedims(y, (1, 3, 2, 4)), d, :, c.kv_heads * B)
    Q = columns(rope(heads(a.Wq), pos))
    K = columns(rope(heads(a.Wk), pos))
    V = columns(heads(a.Wv))

    if !isnothing(cache)
        K = cache.K = cat(cache.K, K; dims=2)
        V = cache.V = cat(cache.V, V; dims=2)
    end

    S = NNlib.batched_mul(NNlib.batched_transpose(K), Q) ./ sqrt(Float32(d))
    S = reshape(S, size(K, 2), T, groups, c.kv_heads * B)
    A = NNlib.softmax(S .+ pos.mask; dims=1)
    Y = NNlib.batched_mul(V, reshape(A, size(K, 2), T * groups, :))
    Y = permutedims(reshape(Y, d, T, c.heads, B), (1, 3, 2, 4))
    project(a.Wo, reshape(Y, D, T, B))
end

function (block::Block)(x, c, pos, cache)
    h = x + block.attention(rmsnorm(x, block.γ₁), c, pos, cache)
    h + block.ffn(rmsnorm(h, block.γ₂))
end

function (model::Transformer)(ids; cache=nothing)
    c = model.config
    T, B = size(ids)
    isnothing(cache) || B == 1 || error("Кеш поддерживает один диалог")
    offset = isnothing(cache) ? 0 : size(first(cache).K, 2)
    T > 0 && T + offset <= c.context || error("Превышена длина контекста")
    pos = Flux.Zygote.ignore() do
        device = Flux.get_device(model.E)
        device(positions(c, T, offset))
    end
    x = NNlib.gather(model.E, ids)

    for (i, block) in enumerate(model.blocks)
        x = block(x, c, pos, isnothing(cache) ? nothing : cache[i])
    end

    h = isnothing(cache) ? x : x[:, end:end, :]
    project(model.E', rmsnorm(h, model.γ))
end
