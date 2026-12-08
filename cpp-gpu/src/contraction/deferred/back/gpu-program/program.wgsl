// A workgroup owns one lane. Shared memo producers have separate passes.
@compute @workgroup_size(128)
fn small(@builtin(local_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    for(var node=params[0u].x;node<params[0u].y;node++) {
        if(id.x<metadata[16u+node*13u+1u]) {calculate(node,id.x,group.x+params[1u].z);}
        storageBarrier();
    }
}
