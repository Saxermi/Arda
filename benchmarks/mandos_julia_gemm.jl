# Julia reference for the Float64 matrix fixture in mandos_performance.py.
using LinearAlgebra, Mmap

function map_input(path, n)
    filesize(path) == 128 + 8 * n^2 || error("unexpected tensor file size")
    open(path) do io
        read(io, 8) == b"ARDATEN1" || error("expected an Arda tensor")
        Mmap.mmap(io, Matrix{Float64}, (n, n), 128)
    end
end

function benchmark(n, duration)
    BLAS.set_num_threads(1)
    a = map_input("a.atn", n)
    b = map_input("b.atn", n)
    # A C-order file is the transposed view in Julia's column-major layout.
    # Multiplying BᵀAᵀ gives the C-order product without a layout copy.
    c = b * a
    products = 0
    start = time_ns()
    elapsed = 0.0
    while elapsed < duration
        c = b * a
        products += 1
        elapsed = (time_ns() - start) / 1e9
    end
    header = open(io -> read(io, 128), "a.atn")
    open("julia.atn", "w") do io
        write(io, header)
        write(io, c)
    end
    println(products, " ", elapsed)
    println(BLAS.get_config())
end

length(ARGS) == 2 || error("usage: julia mandos_julia_gemm.jl SIZE SECONDS")
n, duration = parse(Int, ARGS[1]), parse(Float64, ARGS[2])
16 <= n <= 2048 && 0.25 <= duration <= 60 || error("invalid size or duration")
benchmark(n, duration)
