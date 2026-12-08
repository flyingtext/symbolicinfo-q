@group(0) @binding(4) var<storage, read_write> owners: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> packed: array<atomic<u32>>;
@compute @workgroup_size(64)
fn histogram(@builtin(global_invocation_id) id:vec3<u32>) {
    let ordinal=id.x+id.z*65535u*64u;
    let shots=topology[1];if(ordinal>=shots) {return;}
    let words=(topology[0]+31u)/32u;let base=ordinal*(words+1u);
    let slots=topology[arrayLength(&topology)-2u];
    var hash=2166136261u;
    for(var w=0u;w<words;w++) {hash=(hash^keys[base+w])*16777619u;}
    var slot=hash&(slots-1u);
    loop {
        let claim=atomicCompareExchangeWeak(&owners[slot],0u,ordinal+1u);
        if(!claim.exchanged && claim.old_value==0u) {continue;}
        let owner=select(claim.old_value-1u,ordinal,claim.exchanged);
        var equal=true;
        for(var w=0u;w<words;w++) {if(keys[owner*(words+1u)+w]!=keys[base+w]) {equal=false;break;}}
        if(equal) {atomicAdd(&counts[owner],1u);return;}
        slot=(slot+1u)&(slots-1u);
    }
}
@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) id:vec3<u32>) {
    let ordinal=id.x+id.z*65535u*64u;
    if(ordinal>=topology[1]) {return;}
    let count=atomicLoad(&counts[ordinal]);if(count==0u) {return;}
    let words=(topology[0]+31u)/32u;
    let row=atomicAdd(&packed[0],1u);let base=1u+row*(words+1u);
    for(var w=0u;w<words;w++) {atomicStore(&packed[base+w],keys[ordinal*(words+1u)+w]);}
    atomicStore(&packed[base+words],count);
}
