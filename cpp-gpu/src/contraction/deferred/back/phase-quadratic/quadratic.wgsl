    if(p.mode==8u || p.mode==9u) {
        // Evaluate a quadratic Walsh polynomial on the selected low-bit tile.
        let low=min(p.tile_bits,p.width);let count=1u<<low;
        let base=p.base+(group.x+group.y*groups.x)*count;
        if(base-p.base>=p.size) {return;}
        let terms=p.width*6u+1u;let linear=terms+1u;let pairs=linear+p.width;
        if(p.split!=0u) {
            // PHASE_TABLE_MODULE
        } else {
            if(tid<p.width) {
                var value=local[linear+tid];
                for(var j=max(low,tid+1u);j<p.width;j++) {value+=signed_value(local[pairs+tid*p.width+j],base>>j);}
                if(tid>=low) {value=signed_value(value,base>>tid);}
                fields[tid]=value;
            }
            workgroupBarrier();
            if(tid==0u) {
                var high=local[terms];
                for(var j=low;j<p.width;j++) {high+=fields[j];}
                fields[31u]=high;
            }
        }
        workgroupBarrier();
        for(var j=tid;j<count;j+=64u) {
            let index=base-p.base+j;tile[j]=vec2<f32>(0.0);
            if(index<p.size) {
                var angle=fields[31u]+local[pairs+p.width*p.width+j];
                for(var q=0u;q<low;q++) {angle+=signed_value(fields[q],j>>q);}
                if(p.mode==8u) {tile[j]=initial_value(angle,base+j);}
                else {tile[j]=mul(state[index],exp(angle.y)*vec2<f32>(cos(angle.x),sin(angle.x)));}
            }
        }
        // PHASE_TILE_FUSE_MODULE
        for(var j=tid;j<count;j+=64u) {
            let index=base-p.base+j;
            if(index<p.size) {state[index]=tile[j];}
        }
        return;
    }
