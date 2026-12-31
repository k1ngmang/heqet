const PAD, BOS, SYSTEM, USER, ASSISTANT, EOT = 1:6
const BYTE_BASE = EOT + 1
const BASE_VOCAB = EOT + 256
const TokenPair = Tuple{Int, Int}

chunks(s) = eachmatch(r" ?[\p{L}\p{M}]{1,32}|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]{1,16}|\s", s)
byte_ids(s) = Int.(codeunits(s)) .+ BYTE_BASE

struct Tokenizer
    rank::Dict{TokenPair, Int}
    bytes::Vector{Vector{UInt8}}
end

function Tokenizer(merges=TokenPair[])
    rank = Dict{TokenPair, Int}()
    bytes = [UInt8[] for _ in 1:EOT]
    append!(bytes, [UInt8[i] for i in 0:255])
    for (a, b) in merges
        push!(bytes, vcat(bytes[a], bytes[b]))
        rank[(a, b)] = length(bytes)
    end
    Tokenizer(rank, bytes)
end

Base.length(tok::Tokenizer) = length(tok.bytes)
adjacent(ids) = ((ids[i], ids[i+1]) for i in 1:length(ids)-1)

function merge_pair(ids, pair, token)
    result = Int[]
    i = 1
    while i <= length(ids)
        if i < length(ids) && (ids[i], ids[i+1]) == pair
            push!(result, token)
            i += 2
        else
            push!(result, ids[i])
            i += 1
        end
    end
    result
end

function fit_tokenizer(lines, vocab=8192; budget=2_000_000)
    BASE_VOCAB <= vocab <= typemax(UInt16) || error("Недопустимый размер словаря")
    freq = Dict{String, Int}()
    for line in lines
        for m in chunks(line)
            freq[m.match] = get(freq, m.match, 0) + 1
            budget -= ncodeunits(m.match)
            budget <= 0 && break
        end
        budget <= 0 && break
    end

    words = collect(keys(freq))
    counts = [freq[w] for w in words]
    pieces = byte_ids.(words)
    totals = Dict{TokenPair, Int}()
    locations = Dict{TokenPair, Set{Int}}()

    function index_word!(i, sign)
        for pair in adjacent(pieces[i])
            totals[pair] = get(totals, pair, 0) + sign * counts[i]
            if sign == 1
                push!(get!(Set{Int}, locations, pair), i)
            else
                delete!(locations[pair], i)
                totals[pair] == 0 && delete!(totals, pair)
            end
        end
    end
    for i in eachindex(words)
        index_word!(i, 1)
    end

    merges = TokenPair[]
    for token in BASE_VOCAB+1:vocab
        isempty(totals) && break
        count, pair = maximum((n, p) for (p, n) in totals)
        count < 2 && break
        push!(merges, pair)
        for i in collect(locations[pair])
            index_word!(i, -1)
            pieces[i] = merge_pair(pieces[i], pair, token)
            index_word!(i, 1)
        end
    end
    Tokenizer(merges)
end

function encode(tok::Tokenizer, text::AbstractString)
    ids = Int[]
    for m in chunks(text)
        piece = byte_ids(m.match)
        while length(piece) > 1
            rank, pair = minimum((get(tok.rank, p, typemax(Int)), p) for p in adjacent(piece))
            rank == typemax(Int) && break
            piece = merge_pair(piece, pair, rank)
        end
        append!(ids, piece)
    end
    ids
end

function decode(tok::Tokenizer, ids)
    buffer = IOBuffer()
    for id in ids
        write(buffer, tok.bytes[id])
    end
    String(take!(buffer))
end
