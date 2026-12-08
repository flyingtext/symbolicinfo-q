fn lane_info(slice:u32)->vec2<u32> {
    let ordinal=params[0u].z+slice;
    if(metadata[10u]!=0u) {
        let base=metadata[7u]+slice*2u;
        return vec2<u32>(metadata[base],metadata[base+1u]);
    }
    let raw=ordinal&((1u<<metadata[3u])-1u);
    return vec2<u32>(slice_ordinal(raw),ordinal>>metadata[3u]);
}
@compute @workgroup_size(1)
fn finish() {
    if(params[0u].z==0u && params[1u].z==0u) {
        for(var key=0u;key<metadata[6u];key++) {result[key]=vec4<f32>(0.0);}
    }
    for(var slice=params[1u].z;slice<params[1u].z+params[0u].w;slice++) {
        var value=vec4<f32>(1.0,0.0,0.0,0.0);
        for(var i=0u;i<metadata[5u];i++) {
            value=multiply(value,read_node(metadata[metadata[4u]+i],0u,slice));
        }
        let key=lane_info(slice).y;result[key]=add(result[key],value);
    }
}
