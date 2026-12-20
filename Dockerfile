# syntax=docker/dockerfile:1
# Lucy Engine — Zero-Python Multi-Stage CUDA + Rust Build
# Example:
#   docker build --build-arg BUILD_TARGET=v100-nvlink -t lucy-engine:v100 .
#   docker build --build-arg BUILD_TARGET=p100 -t lucy-engine:p100 .
#   docker build --build-arg BUILD_TARGET=fatbin -t lucy-engine:fatbin .
# Run:
#   docker run --gpus all -p 18095:18095 -v /path/to/models:/models lucy-engine:v100 #     serve /models/NemoChonk-Nano-95B-A7B-Preview --gpus 0,1,2,3 --port 18095

ARG CUDA_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
ARG RUNTIME_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04

FROM ${CUDA_IMAGE} AS builder
ARG BUILD_TARGET=fatbin
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends     curl ca-certificates build-essential pkg-config     && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:/usr/local/cuda/bin:${PATH}"

WORKDIR /src
COPY . .

RUN chmod +x build.sh cuda/*.sh &&     RUSTFLAGS="-C link-arg=-Wl,-rpath,\$ORIGIN" ./build.sh "${BUILD_TARGET}"

FROM ${RUNTIME_IMAGE}
ENV CUDA_MODULE_LOADING=EAGER
WORKDIR /app

COPY --from=builder /src/rust/target/release/lucy-engine /app/lucy-engine
COPY --from=builder /src/cuda/build/libv100_sm70.so /app/libv100_sm70.so

EXPOSE 18088 18089 18090 18095 18097
ENTRYPOINT ["/app/lucy-engine"]
CMD ["doctor"]
