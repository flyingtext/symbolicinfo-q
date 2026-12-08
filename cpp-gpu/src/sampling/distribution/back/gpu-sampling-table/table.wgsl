@group(0) @binding(0) var<storage, read> probabilities: array<f32>;
@group(0) @binding(1) var<storage, read> topology: array<u32>;
@group(0) @binding(2) var<storage, read> randoms: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> cursors: array<u32>;
// Portable modulo-2^64 SplitMix64: WGSL has no native u64 arithmetic.
fn add64(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    let lo=a.x+b.x;return vec2<u32>(lo,a.y+b.y+select(0u,1u,lo<a.x));
}
fn mul_hi(a:u32,b:u32)->u32 {
    let a0=a&65535u;let b0=b&65535u;
    let t=a0*b0;let u=(a>>16u)*b0+(t>>16u);
    let v=a0*(b>>16u)+(u&65535u);
    return (a>>16u)*(b>>16u)+(u>>16u)+(v>>16u);
}
fn mul64(a:vec2<u32>,b:vec2<u32>)->vec2<u32> {
    return vec2<u32>(a.x*b.x,mul_hi(a.x,b.x)+a.x*b.y+a.y*b.x);
}
fn shr64(a:vec2<u32>,n:u32)->vec2<u32> {return vec2<u32>((a.x>>n)|(a.y<<(32u-n)),a.y>>n);}
fn unit64(state:vec2<u32>)->f32 {
    var z=mul64(state^shr64(state,30u),vec2<u32>(0x1ce4e5b9u,0xbf58476du));
    z=mul64(z^shr64(z,27u),vec2<u32>(0x133111ebu,0x94d049bbu));
    z=z^shr64(z,31u);return f32(z.y>>8u)*(1.0/16777216.0);
}
fn rotate32(x:u32,k:u32)->u32 {return (x<<k)|(x>>(32u-k));}
fn shot_unit(state:ptr<function,vec4<u32>>)->f32 {
    var s=*state;let result=rotate32(s.y*5u,7u)*9u;let t=s.y<<9u;
    s.z=s.z^s.x;s.w=s.w^s.y;s.y=s.y^s.z;s.x=s.x^s.w;s.z=s.z^t;s.w=rotate32(s.w,11u);
    *state=s;return f32(result>>8u)*(1.0/16777216.0);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ordinal=id.x+id.z*65535u*64u;
    let qubits=topology[0];let shots=topology[1];let words=(qubits+31u)/32u;
    if(ordinal>=shots) {return;}
    let base=ordinal*(words+1u);
    for(var w=0u;w<=words;w++) {keys[base+w]=0u;}
    var draw=0u;
    let end=arrayLength(&topology);
    let flags=topology[end-1u];let seeded=(flags&2u)!=0u;
    let use_cursor=(flags&8u)!=0u;
    let components=topology[end-5u];let owner_start=end-5u-qubits;
    if(use_cursor){for(var c=0u;c<components;c++){cursors[ordinal*components+c]=1u;}}
    let per_shot=(flags&4u)!=0u;
    var shot_state=vec4<u32>(0u);
    if(per_shot) {
        shot_state=vec4<u32>(randoms[ordinal*4u],randoms[ordinal*4u+1u],randoms[ordinal*4u+2u],randoms[ordinal*4u+3u]);
        if(all(shot_state==vec4<u32>(0u))){shot_state.x=0x9e3779b9u;}
    }
    let stride=vec2<u32>(0x7f4a7c15u,0x9e3779b9u);
    var rng=add64(vec2<u32>(topology[end-4u],topology[end-3u]),mul64(vec2<u32>(ordinal,0u),mul64(vec2<u32>(qubits,0u),stride)));
    for(var remaining=qubits;remaining>0u;remaining--) {
        rng=add64(rng,stride);
        let bit=remaining-1u;let info=2u+bit*3u;
        var node=1u;
        if(use_cursor){node=cursors[ordinal*components+topology[owner_start+bit]];} else {
        for(var depth=0u;depth<topology[info+1u];depth++) {
            let previous=topology[2u+topology[info+2u]+depth];
            node=node*2u+((keys[base+previous/32u]>>(previous%32u))&1u);
        }
        }
        var indexed_u=0.0;
        if(per_shot && (flags&1u)!=0u){indexed_u=shot_unit(&shot_state);}
        let p=probabilities[topology[info]+node];
        var high=p==0.0;
        if(p>0.0 && p<1.0) {
            let position=select(draw,qubits-remaining,(flags&1u)!=0u);
            var u=0.0;
            if(per_shot) {if((flags&1u)!=0u){u=indexed_u;}else{u=shot_unit(&shot_state);}} else if(seeded) {u=unit64(rng);} else {u=bitcast<f32>(randoms[ordinal*qubits+position]);}
            high=u>=p;draw++;keys[base+words]=1u;
        }
        if(high) {keys[base+bit/32u]|=1u<<(bit%32u);}
        if(use_cursor){cursors[ordinal*components+topology[owner_start+bit]]=node*2u+select(0u,1u,high);}
    }
}

// GPU_HISTOGRAM_SHADER
