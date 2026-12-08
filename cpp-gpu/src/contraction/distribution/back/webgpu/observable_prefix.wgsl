
@group(0) @binding(0) var<storage,read> values:array<f32>;
@group(0) @binding(1) var<storage,read> shape:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
// One ordered prefix per circuit: O(batch*width), identical multiply order.
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let row=id.x+id.y*65535u*64u;let width=shape[0];let rows=shape[1];if(row>=rows){return;}
 var prefix=f32(1.0);for(var q=0u;q<width;q++){let at=row*width+q;prefix*=values[at];result[at]=prefix*values[rows*width+at];}
}
