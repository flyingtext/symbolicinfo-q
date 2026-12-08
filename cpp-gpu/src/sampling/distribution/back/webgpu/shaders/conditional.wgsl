// Conservative binary32 enclosures. The absolute guard also covers devices
// that flush subnormal operands/results to zero. CPU certifies RNG decisions.
@group(0) @binding(0) var<storage,read> input: array<f32>;
@group(0) @binding(1) var<storage,read> shape: array<u32>;
@group(0) @binding(2) var<storage,read_write> output: array<vec4<f32>>;
var<private> invalid:bool=false;
fn point(x:f32)->vec2<f32> {
    let bits=bitcast<u32>(x)&0x7fffffffu;
    if(bits>0u && bits<0x00800000u) {return vec2<f32>(-1.1754943508222875e-38,1.1754943508222875e-38);}
    return vec2<f32>(x);
}
fn widen(lo:f32,hi:f32)->vec2<f32> {
    if((bitcast<u32>(lo)&0x7fffffffu)>=0x7149f2cau || (bitcast<u32>(hi)&0x7fffffffu)>=0x7149f2cau) {invalid=true;return vec2<f32>(0.0);}
    let guard=max(max(abs(lo),abs(hi))*0.00000095367431640625,0.000000000000000000000000000000000000752316384526264);
    return vec2<f32>(lo-guard,hi+guard);
}
fn plus(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {return widen(a.x+b.x,a.y+b.y);}
fn neg(a:vec2<f32>)->vec2<f32> {return -a.yx;}
fn times(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    if(all(a==vec2<f32>(0.0)) || all(b==vec2<f32>(0.0))) {return vec2<f32>(0.0);}
    let p=vec4<f32>(a.x*b.x,a.x*b.y,a.y*b.x,a.y*b.y);
    return widen(min(min(p.x,p.y),min(p.z,p.w)),max(max(p.x,p.y),max(p.z,p.w)));
}
fn z(at:u32,conjugate:bool)->vec4<f32> {
    let imaginary=point(input[at+1u]);
    return vec4<f32>(point(input[at]),select(imaginary,neg(imaginary),conjugate));
}
fn mul(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {
    return vec4<f32>(plus(times(a.xy,b.xy),neg(times(a.zw,b.zw))),plus(times(a.xy,b.zw),times(a.zw,b.xy)));
}
fn add(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {return vec4<f32>(plus(a.xy,b.xy),plus(a.zw,b.zw));}
fn norm(a:vec4<f32>)->vec2<f32> {return plus(times(a.xy,a.xy),times(a.zw,a.zw));}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    let ordinal=id.x+id.z*65535u*64u;
    let row=ordinal;if(row>=shape[0u]) {return;}
    let width=shape[1u];let p=row*width;
    if(shape[2u]==0u) {
        let a=z(p,false);let b=z(p+2u,false);
        output[row]=vec4<f32>(norm(add(a,b)),norm(add(a,-b.yxwz)));
        if(invalid) {output[row]=vec4<f32>(-1e30,1e30,-1e30,1e30);}
        return;
    }
    let wires=(width-5u)/8u;
    var value=mul(z(p,true),z(p+2u,false));
    for(var q=0u;q+1u<wires;q++) {
        let f=p+4u+q*8u;
        value=mul(value,add(mul(z(f,true),z(f+4u,false)),mul(z(f+2u,true),z(f+6u,false))));
    }
    let f=p+4u+(wires-1u)*8u;
    output[row]=vec4<f32>(times(mul(mul(value,z(f,true)),z(f+4u,false)).xy,point(input[p+width-1u])),
        times(mul(mul(value,z(f+2u,true)),z(f+6u,false)).xy,point(input[p+width-1u])));
    if(invalid) {output[row]=vec4<f32>(-1e30,1e30,-1e30,1e30);}
}
