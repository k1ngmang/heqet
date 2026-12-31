using Heqet, JSON, LinearAlgebra

function evaluate_file(model, tok, path)
    exact = total = 0
    for line in eachline(path)
        isempty(strip(line)) && continue
        messages = JSON.parse(line)["messages"]
        Heqet.conversation(tok, messages)
        system = first(messages)["role"] == "system" ? first(messages)["content"] : ""
        history = Tuple{String,String}[]

        for i in (isempty(system) ? 1 : 2):2:length(messages)
            question = messages[i]["content"]
            expected = strip(messages[i+1]["content"])
            actual = reply(model, tok, question; history, system)
            total += 1
            exact += actual == expected
            push!(history, (question, actual))
            println(question, " → ", actual)
        end
    end
    println("Точных совпадений: $exact из $total")
end

BLAS.set_num_threads(1)
length(ARGS) == 2 || error("Запуск: julia --project=. scripts/evaluate.jl ВЕСА ДИАЛОГИ.jsonl")
model, tok = load_model(ARGS[1])
evaluate_file(model, tok, ARGS[2])
