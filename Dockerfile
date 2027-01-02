# Same Julia version that generated Manifest.toml.
FROM julia:1.13.5-bookworm

ENV JULIA_DEPOT_PATH=/opt/julia \
    LANG=C.UTF-8

WORKDIR /heqet

# Dependencies change rarely, so install them before copying the sources.
COPY Project.toml Manifest.toml ./
RUN julia --project=. -e 'using Pkg; Pkg.instantiate()'

COPY heqet.jl heqet.toml ./
COPY src src
COPY data/example data/example
RUN julia --project=. -e 'using Pkg; Pkg.precompile(); using Heqet'

# Pretrained weights from the GitHub release.
ARG WEIGHTS_URL=https://github.com/k1ngmang/heqet/releases/download/v0.1.0/heqet-ru.jls
ARG WEIGHTS_SHA256=01759f753a453024e1360b951bd1d15a442a20408833bfff50b3a4eaf9e950c5
ADD --checksum=sha256:${WEIGHTS_SHA256} ${WEIGHTS_URL} weights/heqet-ru.jls

ENTRYPOINT ["julia", "--project=.", "heqet.jl"]
CMD ["chat", "weights/heqet-ru.jls"]
