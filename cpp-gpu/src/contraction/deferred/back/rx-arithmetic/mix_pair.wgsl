struct MixedPair { low:vec2<f32>, high:vec2<f32> }
fn mix_pair(axis:u32,a:vec2<f32>,b:vec2<f32>)->MixedPair {
    let base=axis*6u+2u;
    if((p.pad&(1u<<axis))!=0u) {
        let c=local[base].x;let s=local[base+1u].y;
        return MixedPair(vec2<f32>(c*a.x-s*b.y,c*a.y+s*b.x),
                         vec2<f32>(c*b.x-s*a.y,c*b.y+s*a.x));
    }
    return MixedPair(mul(local[base],a)+mul(local[base+1u],b),
                     mul(local[base+2u],a)+mul(local[base+3u],b));
}
