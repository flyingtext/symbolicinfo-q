fn scaled(v:vec2<f32>, exponent:f32)->vec4<f32> {
    // The submission owns this choice; cached cells are separated by mode.
    if(params[1u].w!=0u) {return vec4<f32>(v,0.0,0.0);}
    let largest=max(abs(v.x),abs(v.y));
    if(largest==0.0) {return vec4<f32>(0.0);}
    let e=frexp(largest).exp;
    return vec4<f32>(ldexp(v,vec2<i32>(-e)),exponent+f32(e),0.0);
}
fn multiply(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {
    return scaled(vec2<f32>(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x),a.z+b.z);
}
fn add(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {
    if(params[1u].w!=0u) {return vec4<f32>(a.xy+b.xy,0.0,0.0);}
    if(all(a.xy==vec2<f32>(0.0))) {return b;}
    if(all(b.xy==vec2<f32>(0.0))) {return a;}
    let e=max(a.z,b.z);
    // A term more than 126 binary places below its peer cannot affect binary32.
    let x=ldexp(a.xy,vec2<i32>(i32(max(-126.0,a.z-e))));
    let y=ldexp(b.xy,vec2<i32>(i32(max(-126.0,b.z-e))));
    return scaled(x+y,e);
}
