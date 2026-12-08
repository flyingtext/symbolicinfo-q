        // Finish the low-axis mixers before the generated values leave shared memory.
        workgroupBarrier();
        for(var axis=0u;axis<p.axes;axis++) {
            let stride=1u<<axis;
            for(var pair_index=tid;pair_index<count/2u;pair_index+=64u) {
                let lo=(pair_index/stride)*(2u*stride)+pair_index%stride;let hi=lo+stride;
                let pair=mix_pair(axis,tile[lo],tile[hi]);tile[lo]=pair.low;tile[hi]=pair.high;
            }
            workgroupBarrier();
        }
