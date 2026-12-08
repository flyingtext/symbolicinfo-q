@group(0) @binding(0) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> metadata: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2<f32>>;
fn multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ordinal=id.x+id.z*65535u*64u;
    if (id.y >= metadata[0]) { return; }
    let base = 1u + id.y*6u;
    let dimension = metadata[base];
    if (ordinal >= dimension/2u) { return; }
    let axis = metadata[base+1u];
    let mask = (1u << axis)-1u;
    let key = (ordinal & mask) | ((ordinal >> axis) << (axis+1u));
    var low = vec2<f32>(1.0, 0.0);
    var high = low;
    for (var i=0u; i<metadata[base+2u]; i++) {
        let offset = metadata[metadata[base+4u]+i];
        let projection = metadata[base+5u]+i*dimension;
        low = multiply(low, values[offset+metadata[projection+key]]);
        high = multiply(high, values[offset+metadata[projection+key+(1u<<axis)]]);
    }
    output[metadata[base+3u]+ordinal] = low+high;
}
