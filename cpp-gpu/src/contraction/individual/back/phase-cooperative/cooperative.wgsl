// One workgroup contracts one requested RX row. Hamming-distance weights
// replace a private exponential array and repeated identical RX butterflies.
var<workgroup> partial:array<vec2<f32>,64>;
@compute @workgroup_size(64)
fn cooperative(@builtin(local_invocation_index) lane:u32,
               @builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>) {
    let i=group.x+group.y*groups.x;
    if(i>=p.count) {return;}
    let key=requests[i].x;let count=1u<<p.axes;let shift=p.width-p.axes;
    let prefix=key&((1u<<shift)-1u);let row_bits=key>>shift;
    var sum=vec2<f32>(0.0);var correction=vec2<f32>(0.0);
    for(var j=lane;j<count;j+=64u) {
        let value=mul(resident(prefix|(j<<shift)),matrices[4u*p.axes+countOneBits(j^row_bits)]);
        let adjusted=value-correction;let next=sum+adjusted;
        correction=(next-sum)-adjusted;sum=next;
    }
    partial[lane]=sum;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u) {
        if(lane<stride) {partial[lane]+=partial[lane+stride];}
        workgroupBarrier();
    }
    if(lane==0u) {result[i]=partial[0];}
}
