# Setup for `driver.c`: the example `examples/tgv2d` without its `run!`. The last value of the file is the
# `Sim`, which the driver advances step by step (`jns_init` runs this file).
using JNavierStokes

Sim(n = (32, 32, 1), L = (2π, 2π, π/16), ν = 1/100, init = :taylor_green_2d, along = :z,
    stop = (t = 1.0,))
