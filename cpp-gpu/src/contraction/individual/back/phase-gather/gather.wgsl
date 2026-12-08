struct Params { begin:u32, count:u32, width:u32, axes:u32 }
@group(0) @binding(0) var<storage,read> source:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read> requests:array<vec2<u32>>;
@group(0) @binding(2) var<storage,read_write> result:array<vec2<f32>>;
@group(0) @binding(3) var<uniform> p:Params;
@group(0) @binding(4) var<storage,read> matrices:array<vec2<f32>>;
fn mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    return vec2<f32>(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let i=id.x+id.y*groups.x*64u;
    if(i>=p.count) {return;}
    let request=requests[p.begin+i];result[request.y]=source[request.x];
}
@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let i=id.x+id.y*groups.x*64u;
    if(i>=p.count) {return;}
    let key=requests[p.begin+i].x;let count=1u<<p.axes;
    var values:array<vec2<f32>,128>;
    for(var j=0u;j<count;j++) {values[j]=source[i*count+j];}
    for(var axis=0u;axis<p.axes;axis++) {
        let row=(key>>(p.width-p.axes+axis))&1u;let base=axis*4u;
        let rx=all(matrices[base]==matrices[base+3u]) && all(matrices[base+1u]==matrices[base+2u]) && matrices[base].y==0.0 && matrices[base+1u].x==0.0;
        for(var j=0u;j<(count>>(axis+1u));j++) {
            let a=values[2u*j];let b=values[2u*j+1u];
            if(rx) {
                let x=select(a,b,row!=0u);let y=select(b,a,row!=0u);
                let c=matrices[base].x;let s=matrices[base+1u].y;
                values[j]=vec2<f32>(c*x.x-s*y.y,c*x.y+s*y.x);
            } else {values[j]=mul(matrices[base+2u*row],a)+mul(matrices[base+2u*row+1u],b);}
        }
    }
    result[i]=values[0];
}

// Up to four resident chunks can be read and contracted directly, without
// an expanded intermediate array or one gather dispatch per chunk.
@group(0) @binding(5) var<storage,read> source1:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read> source2:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read> source3:array<vec2<f32>>;
fn resident(key:u32)->vec2<f32> {
    let offset=key%p.begin;
    switch(key/p.begin) {
        case 0u: {return source[offset];}
        case 1u: {return source1[offset];}
        case 2u: {return source2[offset];}
        default: {return source3[offset];}
    }
}
@compute @workgroup_size(64)
fn fused(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let i=id.x+id.y*groups.x*64u;
    if(i>=p.count) {return;}
    let key=requests[i].x;let count=1u<<p.axes;
    let prefix=key&((1u<<(p.width-p.axes))-1u);
    var values:array<vec2<f32>,128>;
    for(var j=0u;j<count;j++) {values[j]=resident(prefix|(j<<(p.width-p.axes)));}
    for(var axis=0u;axis<p.axes;axis++) {
        let row=(key>>(p.width-p.axes+axis))&1u;let base=axis*4u;
        let rx=all(matrices[base]==matrices[base+3u]) && all(matrices[base+1u]==matrices[base+2u]) && matrices[base].y==0.0 && matrices[base+1u].x==0.0;
        for(var j=0u;j<(count>>(axis+1u));j++) {
            let a=values[2u*j];let b=values[2u*j+1u];
            if(rx) {
                let x=select(a,b,row!=0u);let y=select(b,a,row!=0u);
                let c=matrices[base].x;let s=matrices[base+1u].y;
                values[j]=vec2<f32>(c*x.x-s*y.y,c*x.y+s*y.x);
            } else {values[j]=mul(matrices[base+2u*row],a)+mul(matrices[base+2u*row+1u],b);}
        }
    }
    result[i]=values[0];
}

// PHASE_COOPERATIVE_MODULE
