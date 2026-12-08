struct Params { size: u32, width: u32, axis: u32, mode: u32, base: u32, axes: u32, uniform_input: u32, pad: u32, tile_bits:u32, split:u32, left_table:u32, right_table:u32 }
@group(0) @binding(0) var<storage, read_write> state: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> local: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read_write> spectrum: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> state_peer: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> spectrum_peer: array<vec2<f32>>;
var<workgroup> fields: array<vec2<f32>,32>;
var<workgroup> tile: array<vec2<f32>,512>;
fn mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
// RX_ARITHMETIC_MODULE
fn signed_value(value:vec2<f32>,bits:u32)->vec2<f32> {
    return select(value,-value,(bits&1u)!=0u);
}
fn initial_value(phase:vec2<f32>,key:u32)->vec2<f32> {
    var value=exp(phase.y)*vec2<f32>(cos(phase.x),sin(phase.x));
    if(p.uniform_input!=0u) {value=mul(value,local[p.width*6u]);}
    else {for(var q=0u;q<p.width;q++) {value=mul(value,local[q*6u+((key>>q)&1u)]);}}
    return value;
}
// PHASE_AXIS_INDEX_MODULE
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) tid: u32,
        @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let k=id.x+id.y*groups.x*64u;
    // PHASE_QUADRATIC_MODULE
    // PHASE_AXIS_TRANSFORM_MODULE
    // PHASE_INPLACE_MODULE
    let cross=p.mode==6u || p.mode==7u;
    if(k>=select(p.size/2u,p.size,cross)) {return;}
    let stride=1u<<p.axis;
    let lo=select((k/stride)*(2u*stride)+k%stride,k,cross);
    let hi=lo+stride;
    if(p.mode==0u || p.mode==6u) {
        let a=spectrum[lo];var b:vec2<f32>;
        if(cross) {b=spectrum_peer[k];} else {b=spectrum[hi];}
        spectrum[lo]=a+b;
        if(cross) {spectrum_peer[k]=a-b;} else {spectrum[hi]=a-b;}
    } else {
        let a=state[lo];var b:vec2<f32>;
        if(cross) {b=state_peer[k];} else {b=state[hi];}
        let pair=mix_pair(p.axis,a,b);state[lo]=pair.low;
        if(cross) {state_peer[k]=pair.high;} else {state[hi]=pair.high;}
    }
}
