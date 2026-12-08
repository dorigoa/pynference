"""MPS (Metal) backend modules: shader library, dequant/GEMV, model glue.

Importing this package must stay cheap and Triton-free (C16/C17); the shader
sources live in `shaders/*.metal` and are compiled on first use by
`metal.library(name)`.
"""