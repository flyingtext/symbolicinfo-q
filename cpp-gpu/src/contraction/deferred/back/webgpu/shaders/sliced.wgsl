// Every cell carries a binary exponent; normalization stays on the GPU.
@group(0) @binding(0) var<storage,read_write> arena: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> constants: array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> metadata: array<u32>;
@group(0) @binding(3) var<uniform> params: array<vec4<u32>,2>;
@group(0) @binding(4) var<storage,read_write> result: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> retained: array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> outer_arena: array<vec4<f32>>;
// BINARY_SCALE_SHADER
fn projected(base:u32,key:u32)->u32 {
    return metadata[metadata[base]+(key&2047u)] | metadata[metadata[base+1u]+(key>>11u)];
}
// SLICE_ORDINAL_SHADER
// GPU_KEY_SLICE_SHADER
// The host encodes each dependency slot with the writer/reuse action. This
// avoids gathering slice bits again for every operand of every tensor cell.
// GPU_UNIFORM_SHADER
// GPU_DEPENDENCY_SHADER
fn calculate(node:u32,key:u32,slice:u32) {
    let base=16u+node*13u;
    let row=uniform_row(base,slice);
    let output=(row-params[1u].z)*metadata[2u]+metadata[base]+key;
    let mode=metadata[base+11u];
    let cached=metadata[base+8u];
    let action=metadata[params[1u].x+node*params[1u].y+row];
    if(action==0xffffffffu) {return;}
    if(reuse_memo(base,key,row,output,mode,cached,action)) {return;}
    var value=vec4<f32>(0.0);
    if(node<metadata[0u]) {
        let info=lane_info(row);
        var fixed=0u;
        for(var c=0u;c<metadata[base+7u];c++) {
            let p=metadata[base+6u]+c*2u;
            fixed |= ((info.x>>metadata[p])&1u)<<metadata[p+1u];
        }
        let k=fixed|projected(metadata[base+3u],key);
        value=scaled(constants[metadata[metadata[base+5u]+info.y]+k],0.0);
    } else {
        let axis=metadata[base+2u];let mask=(1u<<axis)-1u;
        let low=(key&mask)|((key&~mask)<<1u);let high=low|(1u<<axis);
        var a=vec4<f32>(1.0,0.0,0.0,0.0);var b=a;
        for(var i=0u;i<metadata[base+4u];i++) {
            let p=metadata[base+3u]+i*3u;
            a=multiply(a,read_node(metadata[p],projected(p+1u,low),slice));
            b=multiply(b,read_node(metadata[p],projected(p+1u,high),slice));
        }
        value=add(a,b);
    }
    store_memo(node,base,key,row,output,mode,cached,value);
}
@compute @workgroup_size(128)
fn large(@builtin(global_invocation_id) id:vec3<u32>) {
    let node=params[0u].x;let key=id.x+id.z*65535u*128u;
    if(key<metadata[16u+node*13u+1u] && id.y<params[0u].w) {calculate(node,key,id.y+params[1u].z);}
}
// GPU_PROGRAM_SHADER
// GPU_OUTER_SHADER
