    if(p.mode==1u || p.mode==3u || p.mode==10u) {
        if(k>=p.size) {return;}
        var angle:vec2<f32>;
        if(p.mode==10u) {angle=state[k];} else {angle=spectrum[k];}
        if(p.mode==3u) {state[k]=mul(state[k],exp(angle.y)*vec2<f32>(cos(angle.x),sin(angle.x)));}
        else {state[k]=initial_value(angle,p.base+k);}
        return;
    }
