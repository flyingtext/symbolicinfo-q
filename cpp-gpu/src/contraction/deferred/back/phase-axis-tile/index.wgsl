// Tile lanes keep 16 adjacent cells while higher axes share workgroup memory.
fn tile_index(start:u32,j:u32)->u32 {
    if(p.mode==4u || p.mode==5u) {return start*(1u<<p.tile_bits)+j;}
    let middle=max(p.axis,4u)-4u;let mask=(1u<<middle)-1u;
    return ((start&mask)<<4u)|((start>>middle)<<(p.axis+p.axes))|(j&15u)|((j>>4u)<<p.axis);
}
