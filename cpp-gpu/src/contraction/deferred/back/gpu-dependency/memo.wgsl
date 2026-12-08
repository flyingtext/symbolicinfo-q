fn memo_slot(node:u32,slice:u32)->u32 {
    let row=uniform_row(16u+node*13u,slice);
    return metadata[params[1u].x+node*params[1u].y+row]>>1u;
}
fn read_node(node:u32,key:u32,slice:u32)->vec4<f32> {
    let base=16u+node*13u;
    if(metadata[base+11u]==2u) {
        return retained[metadata[base+8u]+memo_slot(node,slice)*metadata[base+1u]+key];
    }
    let row=uniform_row(base,slice);
    return arena[(row-params[1u].z)*metadata[2u]+metadata[base]+key];
}
fn reuse_memo(base:u32,key:u32,row:u32,output:u32,mode:u32,cached:u32,action:u32)->bool {
    if(mode==2u && (action&1u)!=0u) {return true;}
    if(mode==1u && action!=0u) {
        let value=retained[cached+(action-1u)*metadata[base+1u]+key];
        arena[output]=value;
        if(action-1u!=row) {retained[cached+row*metadata[base+1u]+key]=value;}
        return true;
    }
    return false;
}
fn store_memo(node:u32,base:u32,key:u32,row:u32,output:u32,mode:u32,cached:u32,value:vec4<f32>) {
    if(mode==2u) {retained[cached+memo_slot(node,row)*metadata[base+1u]+key]=value;}
    else {
        arena[output]=value;
        if(mode==1u) {retained[cached+row*metadata[base+1u]+key]=value;}
    }
}
