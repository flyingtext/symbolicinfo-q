    if(p.mode==4u || p.mode==5u || p.mode==11u || p.mode==12u) {
        let start=group.x+group.y*groups.x;
        let higher=p.mode==11u || p.mode==12u;
        let count=select(1u<<p.tile_bits,16u<<p.axes,higher);
        if(start>=(p.size+count-1u)/count) {return;}
        let is_spectrum=p.mode==4u || p.mode==11u;
        for(var j=tid;j<count;j+=64u) {
            let index=tile_index(start,j);tile[j]=vec2<f32>(0.0);
            if(index<p.size) {
                if(is_spectrum) {tile[j]=spectrum[index];} else {tile[j]=state[index];}
            }
        }
        workgroupBarrier();
        for(var axis=0u;axis<p.axes;axis++) {
            let stride=1u<<(axis+select(0u,4u,higher));
            for(var pair_index=tid;pair_index<count/2u;pair_index+=64u) {
                let lo=(pair_index/stride)*(2u*stride)+pair_index%stride;let hi=lo+stride;
                let a=tile[lo];let b=tile[hi];
                if(is_spectrum) {tile[lo]=a+b;tile[hi]=a-b;}
                else {let pair=mix_pair(p.axis+axis,a,b);tile[lo]=pair.low;tile[hi]=pair.high;}
            }
            workgroupBarrier();
        }
        for(var j=tid;j<count;j+=64u) {
            let index=tile_index(start,j);
            if(index<p.size) {
                if(is_spectrum) {spectrum[index]=tile[j];} else {state[index]=tile[j];}
            }
        }
        return;
    }
