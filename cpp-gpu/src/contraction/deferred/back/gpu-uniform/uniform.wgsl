// The host marks dependency-free, identical-key nodes only when 0098 is enabled.
fn uniform_row(base:u32,slice:u32)->u32 {
    return select(slice,0u,metadata[base+9u]!=0u);
}
