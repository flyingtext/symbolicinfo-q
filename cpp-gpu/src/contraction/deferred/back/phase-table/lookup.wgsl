            let left=p.left_table+((base>>low)&((1u<<(p.split-low))-1u))*(low+1u);
            let right=p.right_table+(base>>p.split)*(p.split+1u);
            if(tid<low) {fields[tid]=local[linear+tid]+(local[left+1u+tid]+local[right+1u+tid]);}
            else if(tid<p.split) {fields[tid]=signed_value(local[right+1u+tid],base>>tid);}
            workgroupBarrier();
            if(tid==0u) {
                var high=local[terms]+(local[left]+local[right]);
                for(var j=low;j<p.split;j++) {high+=fields[j];}
                fields[31u]=high;
            }
