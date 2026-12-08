struct Metadata { words: array<vec4<u32>,4096> }
struct Request { shots:u32, indexed:u32, stride:u32, pad:u32 }
@group(0) @binding(0) var<uniform> topology:Metadata;
@group(0) @binding(1) var<storage,read> coefficients:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> randoms:array<u32>;
@group(0) @binding(3) var<storage,read_write> work:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> branches:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> keys:array<u32>;
@group(0) @binding(6) var<uniform> request:Request;
var<workgroup> left:array<f32,32>;
var<workgroup> right:array<f32,32>;
var<workgroup> selected:u32;
var<workgroup> scale:f32;
fn word(index:u32)->u32 { return topology.words[index/4u][index%4u]; }
fn mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {return vec2<f32>(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn norm(a:vec2<f32>)->f32 {return a.x*a.x+a.y*a.y;}
fn rotate(x:u32,k:u32)->u32 {return (x<<k)|(x>>(32u-k));}
fn unit(state:ptr<function,vec4<u32>>)->f32 {
    var s=*state;let result=rotate(s.y*5u,7u)*9u;let t=s.y<<9u;
    s.z^=s.x;s.w^=s.y;s.y^=s.z;s.x^=s.w;s.z^=t;s.w=rotate(s.w,11u);
    *state=s;return f32(result>>8u)*(1.0/16777216.0);
}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let shot=group.x+group.y*groups.x;
    if(shot>=request.shots){return;}
    let base=shot*word(2u);let key=shot*request.stride;
    for(var i=lane;i<request.stride;i+=32u){keys[key+i]=0u;}
    if(lane==0u){work[base]=vec2<f32>(1.0,0.0);}
    storageBarrier();
    var state=vec4<u32>(0u);var draw=0u;
    if(request.indexed!=0u){
        state=vec4<u32>(randoms[shot*4u],randoms[shot*4u+1u],randoms[shot*4u+2u],randoms[shot*4u+3u]);
        if(all(state==vec4<u32>(0u))){state.x=0x9e3779b9u;}
    }
    var size=1u;
    for(var step=0u;step<word(1u);step++) {
        let descriptor=8u+step*8u;
        let qubit=word(descriptor);let bit=1u<<word(descriptor+1u);
        for(var input=0u;input<word(descriptor+2u);input++) {
            let offset=word(descriptor+3u)+input*2u;
            for(var i=lane;i<size;i+=32u){
                let value=work[base+i];work[base+i+size]=mul(value,coefficients[offset+1u]);work[base+i]=mul(value,coefficients[offset]);
            }
            storageBarrier();size*=2u;
        }
        let half=size/2u;var low_mass=0.0;var high_mass=0.0;
        for(var i=lane;i<half;i+=32u) {
            let low=(i&(bit-1u))|((i&~(bit-1u))<<1u);
            var a=work[base+low];var b=work[base+(low|bit)];
            for(var term=0u;term<word(descriptor+4u);term++) {
                let mask=word(word(descriptor+5u)+term);let rotation=coefficients[word(descriptor+6u)+term];
                let odd=(countOneBits(low&mask)&1u)!=0u;
                let ci=select(rotation.y,-rotation.y,odd);let di=select(rotation.y,-rotation.y,odd!=((mask&bit)!=0u));
                a=mul(a,vec2<f32>(rotation.x,ci));b=mul(b,vec2<f32>(rotation.x,di));
            }
            let output=word(descriptor+7u);
            let zero=mul(coefficients[output],a)+mul(coefficients[output+1u],b);
            let one=mul(coefficients[output+2u],a)+mul(coefficients[output+3u],b);
            branches[base+i]=zero;branches[base+i+half]=one;
            low_mass+=norm(zero);high_mass+=norm(one);
        }
        left[lane]=low_mass;right[lane]=high_mass;
        workgroupBarrier();storageBarrier();
        if(lane==0u) {
            var a=0.0;var b=0.0;
            for(var i=0u;i<32u;i++){a+=left[i];b+=right[i];}
            let total=a+b;let p=a/total;
            var high=p==0.0;
            if(p>0.0 && p<1.0){
                var random=0.0;
                if(request.indexed!=0u){random=unit(&state);}else{random=bitcast<f32>(randoms[shot*word(0u)+draw]);}
                draw++;high=random>=p;
            }
            let mass=select(a,b,high);
            if(!(total>0.0) || !(mass>0.0) || !(total<3.402823e38)) {
                keys[key+request.stride-1u]=1u;scale=0.0;
            }else{scale=1.0/sqrt(mass);}
            selected=select(0u,half,high);
            if(high){keys[key+qubit/32u]|=1u<<(qubit%32u);}
        }
        workgroupBarrier();
        for(var i=lane;i<half;i+=32u){work[base+i]=branches[base+i+selected]*scale;}
        storageBarrier();size=half;
    }
}
