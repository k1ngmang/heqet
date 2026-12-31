function cross_entropy(logits, targets, mask)
    V = size(logits, 1)
    indices, weights = Flux.Zygote.ignore() do
        device = Flux.get_device(logits)
        offsets = vec(targets) .+ V .* (0:length(targets)-1)
        device(Int32.(offsets)), device(vec(mask) ./ sum(mask))
    end
    logp = NNlib.logsoftmax(logits; dims=1)
    -sum(logp[indices] .* weights)
end

function update!(model, opt, batch)
    x, y, mask = batch
    ids = Flux.get_device(model.E)(Int32.(x))
    loss, grads = Flux.withgradient(model) do m
        cross_entropy(m(ids), y, mask)
    end
    isfinite(loss) || error("Ошибка обучения стала нечисловой")

    arrays = Flux.trainables(grads[1])
    grad_norm = sqrt(sum(g -> sum(abs2, g), arrays))
    isfinite(grad_norm) || error("Градиент стал нечисловым")
    if grad_norm > 1
        for g in arrays
            g ./= grad_norm
        end
    end
    Flux.update!(opt, model, grads[1])
    loss
end

function evaluate(model, data, batch_size; batches=4)
    rng = Xoshiro(2026)
    total, tokens = 0.0, 0
    for _ in 1:batches
        x, y, mask = batch(rng, data, batch_size, model.config.context)
        n = Int(sum(mask))
        ids = Flux.get_device(model.E)(Int32.(x))
        total += n * cross_entropy(model(ids), y, mask)
        model.E isa Matrix || GC.gc(false)
        tokens += n
    end
    total / tokens
end

function learning_rate(step, steps, peak, warmup)
    step <= warmup && return peak * step / warmup
    progress = (step - warmup) / (steps - warmup)
    peak * (0.1 + 0.9 * (1 + cospi(progress)) / 2)
end

function save(path, state)
    serialize(path * ".tmp", state)
    Base.Filesystem.rename(path * ".tmp", path)
end

function load_model(path)
    isfile(path) || error("Файл весов не найден: $path")
    state = deserialize(path)
    state.model, state.tok
end

function initialize(dir, stage, spec)
    (; config, tok) = deserialize(joinpath(dir, "data.jls"))
    Random.seed!(spec.seed)
    model = if stage == "pretrain"
        Transformer(config)
    else
        base, tokenizer = load_model(joinpath(dir, "pretrain.jls"))
        base.config == config && tokenizer.rank == tok.rank || error("Данные и модель несовместимы")
        base
    end

    opt = Flux.setup(model) do _, w
        λ = ndims(w) == 1 ? 0f0 : Float32(spec.decay)
        Optimisers.AdamW(Float32(spec.lr), (0.9f0, 0.95f0), λ)
    end
    (; model, tok, opt, rng=Xoshiro(spec.seed), step=0, best=Inf, spec)
end

function train(dir, stage; steps, batch_size, lr, warmup, every, decay=0.0, seed=42,
               device=Flux.cpu_device(), stop_after=nothing, epochs=1)
    stage in ("pretrain", "sft") || error("Неизвестный этап $stage")
    stop_after === nothing || stop_after > 0 || error("Число шагов должно быть положительным")
    spec = (; steps, batch_size, lr, warmup, every, decay, seed)
    if epochs != 1
        steps == "epoch" && epochs isa Int && epochs > 0 || error("Проверь число эпох")
        spec = (; spec..., epochs)
    end
    resume = joinpath(dir, "$stage-resume.jls")
    output = joinpath(dir, "$stage.jls")
    state = if isfile(resume)
        saved = deserialize(resume)
        (; config, tok) = deserialize(joinpath(dir, "data.jls"))
        saved.model.config == config && saved.tok.rank == tok.rank ||
            error("Контрольная точка несовместима с данными в $dir")
        saved
    else
        initialize(dir, stage, spec)
    end
    state.spec == spec || error("Параметры запуска изменились. Восстанови настройки или создай новый каталог.")
    (; tok, rng, best) = state

    data = dataset(dir, stage, "train")
    val = dataset(dir, stage, "val")
    context = state.model.config.context
    order = steps == "epoch" ? epoch_batches(data, batch_size, context, seed) : nothing
    if !isnothing(order)
        per_epoch = length(order)
        steps = per_epoch * epochs
        warmup = min(warmup, max(1, steps ÷ 10))
    end
    min(steps, batch_size, every, lr) > 0 && 0 <= warmup <= steps ||
        error("Проверь настройки обучения $stage")

    println(stage, " · ", sum(length, Flux.trainables(state.model)), " параметров · шаг ", state.step, "/", steps)
    if state.step == steps
        isfile(output) || save(output, (; model=state.model, tok))
        return output
    end

    model, opt = device((state.model, state.opt))
    on_gpu = !(model.E isa Matrix)
    label = on_gpu ? (Sys.isapple() ? "GPU · Metal" : "GPU") : "CPU"
    println(label, " · первый шаг включает компиляцию Julia")
    flush(stdout)
    last_step = isnothing(stop_after) ? steps : min(steps, state.step + stop_after)
    total, tokens = 0.0, 0
    started = time()
    for step in state.step+1:last_step
        η = learning_rate(step, steps, lr, warmup)
        Optimisers.adjust!(opt, Float32(η))
        if isnothing(order)
            examples = batch(rng, data, batch_size, context)
        else
            epoch, index = divrem(step - 1, per_epoch)
            if epoch > 0 && (index == 0 || step == state.step + 1)
                order = epoch_batches(data, batch_size, context, seed + epoch)
            end
            examples = batch(data, order[index + 1], context)
        end
        loss = update!(model, opt, examples)
        on_gpu && GC.gc(false)
        n = Int(sum(examples[3]))
        total += loss * n
        tokens += n

        done = step - state.step
        done == 1 && (started = time())
        checkpoint = step % every == 0 || step == last_step
        if done == 1 || step % 50 == 0 || checkpoint
            @printf("%s %d/%d   train %.4f   η %.2e", stage, step, steps, total / tokens, η)
            if done > 1
                seconds = (time() - started) / (done - 1)
                @printf("   %.3f с/шаг   осталось ~%d мин", seconds, ceil(Int, seconds * (steps - step) / 60))
            end
            println()
            flush(stdout)
        end

        if checkpoint
            score = evaluate(model, val, batch_size)
            isfinite(score) || error("Нечисловая ошибка на валидации")
            weights = (; model=Flux.cpu(model), tok)
            if score < best
                best = score
                save(joinpath(dir, "$stage-best.jls"), weights)
            end
            save(resume, (; weights..., opt=Flux.cpu(opt), rng, step, best, spec))
            @printf("Проверка %.4f · сохранён шаг %d\n", score, step)
            flush(stdout)
            total, tokens = 0.0, 0
            step == steps && save(output, weights)
        end
    end
    last_step == steps ? output : nothing
end
