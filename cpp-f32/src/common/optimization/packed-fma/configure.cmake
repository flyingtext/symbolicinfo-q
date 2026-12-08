# Build Command: explicit fused arithmetic in packed kernels only.
option(CARRIER_FMA "Opt into fused multiply-add in packed float kernels" OFF)
if(CARRIER_FMA)
    add_compile_definitions(CARRIER_FMA=1)
endif()
