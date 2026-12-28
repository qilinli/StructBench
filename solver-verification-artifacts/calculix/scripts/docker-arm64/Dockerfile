FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    gfortran gcc g++ cmake make \
    libopenblas-dev liblapack-dev libarpack2-dev libspooles-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/ccx
COPY AUDIT_src/CMakeLists.txt /opt/ccx/CMakeLists.txt
COPY AUDIT_src/cmake /opt/ccx/cmake
COPY AUDIT_src/src /opt/ccx/src
RUN cmake -S /opt/ccx -B /opt/ccx/build/gnu-lp64 -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/ccx/build/gnu-lp64 -j"$(nproc)" \
    && ln -s /opt/ccx/build/gnu-lp64/CalculiX /usr/local/bin/ccx
ENTRYPOINT ["/usr/local/bin/ccx"]
