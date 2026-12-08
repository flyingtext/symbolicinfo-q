// Header word 11 is the per-execution traversal policy, shared with host lanes.
fn slice_ordinal(raw:u32)->u32 {
    return select(raw,raw^(raw>>1u),metadata[11u]!=0u);
}
