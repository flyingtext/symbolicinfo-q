fn outer_read(node:u32,key:u32,query:u32)->vec4<f32> {
    let outer_base=metadata[8u];let base=metadata[outer_base+5u]+node*8u;
    if(node<metadata[outer_base+1u]) {
        let original=16u+metadata[base+5u]*13u;
        let slot=key+metadata[metadata[original+12u]+query]*metadata[base+1u];
        return retained[metadata[original+8u]+slot];
    }
    return outer_arena[query*metadata[outer_base]+metadata[base]+key];
}
@compute @workgroup_size(128)
fn outer_step(@builtin(global_invocation_id) id:vec3<u32>) {
    let outer_base=metadata[8u];let node=params[1u].z;
    let base=metadata[outer_base+5u]+node*8u;let key=id.x+id.z*65535u*128u;
    if(key>=metadata[base+1u] || id.y>=metadata[6u]) {return;}
    let axis=metadata[base+2u];let mask=(1u<<axis)-1u;
    let low=(key&mask)|((key&~mask)<<1u);let high=low|(1u<<axis);
    var a=vec4<f32>(1.0,0.0,0.0,0.0);var b=a;
    for(var i=0u;i<metadata[base+4u];i++) {
        let p=metadata[base+3u]+i*3u;
        a=multiply(a,outer_read(metadata[p],projected(p+1u,low),id.y));
        b=multiply(b,outer_read(metadata[p],projected(p+1u,high),id.y));
    }
    outer_arena[id.y*metadata[outer_base]+metadata[base]+key]=add(a,b);
}
@compute @workgroup_size(128)
fn outer_finish(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=metadata[6u]) {return;}
    let outer_base=metadata[8u];var value=vec4<f32>(1.0,0.0,0.0,0.0);
    for(var i=0u;i<metadata[outer_base+4u];i++) {
        value=multiply(value,outer_read(metadata[metadata[outer_base+3u]+i],0u,id.x));
    }
    result[id.x]=value;
}
