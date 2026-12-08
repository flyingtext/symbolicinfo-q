// Resident RY(input) -> CX(0,1)..CX(n-2,n-1) -> RX(theta) readout.
// p.selected=0 consumes projected inputs (angle=pi*tanh(x)); 1 consumes angles.
// f32 arithmetic avoids division by cos(angle) and remains finite at zero factors.
@compute @workgroup_size(256) fn quantum_forward(@builtin(global_invocation_id) id:vec3<u32>){
 let b=index(id);if(b>=p.rows){return;}var prefix=1.0;
 for(var q=0u;q<p.cols;q++){
  var angle=f32(input[b*p.cols+q]);if(p.selected==0u){angle=3.141592653589793*tanh(angle);}
  prefix*=cos(angle);output[b*p.cols+q]=f32(cos(f32(weights[q]))*prefix);
 }
}
@compute @workgroup_size(256) fn quantum_backward(@builtin(global_invocation_id) id:vec3<u32>){
 let b=index(id);if(b>=p.rows){return;}
 var prefix:array<f32,65>;var cosines:array<f32,64>;var angles:array<f32,64>;prefix[0]=1.0;
 for(var q=0u;q<p.cols;q++){
  angles[q]=3.141592653589793*tanh(f32(input[b*p.cols+q]));
  cosines[q]=cos(angles[q]);prefix[q+1u]=prefix[q]*cosines[q];
 }
 var carried=0.0;
 for(var k=p.cols;k>0u;k--){let q=k-1u;let g=f32(auxiliary[b*p.cols+q]);let theta=f32(weights[q]);
  variance[b*p.cols+q]=f32(-g*sin(theta)*prefix[q+1u]);
  carried+=g*cos(theta);let t=tanh(f32(input[b*p.cols+q]));
  output[b*p.cols+q]=f32(-sin(angles[q])*prefix[q]*carried*3.141592653589793*(1.0-t*t));
  carried*=cosines[q];
 }
}
@compute @workgroup_size(256) fn quantum_weight_grad(@builtin(global_invocation_id) id:vec3<u32>){
 let q=index(id);if(q>=p.cols){return;}var value=0.0;
 for(var b=0u;b<p.rows;b++){value+=f32(input[b*p.cols+q]);}
 gradients[q]+=f32(value);
}


// Hamming Grover: learned product-state phase oracle, then uniform RX mixer.
// RX(beta)^n = H^n exp(-i beta sum Z/2) H^n (Walsh/Fourier on bit strings).
// T=ceil(sqrt(n)); exact state is a sum of T+1 product states, not 2^n amplitudes.
fn gr_mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{return vec2<f32>(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn gr_conj(a:vec2<f32>)->vec2<f32>{return vec2<f32>(a.x,-a.y);}
fn gr_i(a:vec2<f32>)->vec2<f32>{return vec2<f32>(-a.y,a.x);}
fn gr_phase(x:f32)->vec2<f32>{return vec2<f32>(cos(x),sin(x));}
fn gr_rounds()->u32{return u32(ceil(sqrt(f32(p.cols))));}
fn gr_birth(j:u32)->u32{if(j==0u){return 0u;}return j-1u;}
fn gr_weight(q:u32,side:u32)->f32{if(side==1u){return f32(gradients[q]);}return f32(weights[q]);}
fn gr_overlap(x:f32,y:f32,d:f32)->vec2<f32>{return vec2<f32>(cos(0.5*d)*cos(0.5*(x-y)),-sin(0.5*d)*sin(0.5*(x+y)));}
fn gr_evaluate(b:u32,side:u32,paired:bool,backward:bool){
 let n=p.cols;let T=gr_rounds();let rank=T+1u;let stride=n+2u*T;let one=vec2<f32>(1.0,0.0);
 var a:array<f32,64>;var t:array<f32,64>;var g:array<f32,64>;var y:array<f32,64>;var da:array<f32,64>;var dw:array<f32,80>;
 var time:array<f32,9>;var d:array<f32,9>;var gd:array<f32,9>;
 var coef:array<vec2<f32>,9>;var gc:array<vec2<f32>,9>;var source:array<vec2<f32>,8>;coef[0]=one;
 var pref:array<vec2<f32>,65>;var cross:array<vec2<f32>,65>;var f:array<vec2<f32>,64>;var z:array<vec2<f32>,64>;pref[0]=one;
 for(var q=0u;q<n;q++){var x=f32(input[b*n+q]);if(side==1u){x=f32(auxiliary[b*n+q]);}a[q]=x;if(backward || paired || p.selected==0u){a[q]=3.141592653589793*tanh(x);}t[q]=gr_weight(q,side);if(backward){g[q]=f32(auxiliary[b*n+q]);}}
 for(var r=0u;r<T;r++){time[r+1u]=time[r]+gr_weight(n+2u*r+1u,side);}
 for(var r=0u;r<T;r++){var s=vec2<f32>(0.0);for(var j=0u;j<=r;j++){var ov=one;let delta=time[r]-time[gr_birth(j)];for(var q=0u;q<n;q++){ov=gr_mul(ov,gr_overlap(t[q],select(a[q],t[q],j!=0u),delta));}s+=gr_mul(coef[j],ov);}source[r]=s;coef[r+1u]=gr_mul(gr_phase(gr_weight(n+2u*r,side))-one,s);}
 for(var j=0u;j<rank;j++){d[j]=time[T]-time[gr_birth(j)];var local=0.0;let mass=dot(coef[j],coef[j]);
  for(var q=0u;q<n;q++){let x=select(a[q],t[q],j!=0u);let obs=cos(d[j])*cos(x);y[q]+=mass*obs;
   if(backward){local+=g[q]*obs;let dx=-g[q]*mass*cos(d[j])*sin(x);if(j==0u){da[q]+=dx;}else{dw[q]+=dx;}gd[j]-=g[q]*mass*sin(d[j])*cos(x);}}
  if(backward){gc[j]+=2.0*local*coef[j];}}
 for(var j=0u;j<rank;j++){for(var k=j+1u;k<rank;k++){
  let delta=d[k]-d[j];let sum=d[k]+d[j];let cdlt=cos(0.5*delta);let sdlt=sin(0.5*delta);let csum=cos(0.5*sum);let ssum=sin(0.5*sum);cross[0]=vec2<f32>(0.0);
  for(var q=0u;q<n;q++){let x=select(a[q],t[q],j!=0u);let yy=select(a[q],t[q],k!=0u);f[q]=gr_overlap(x,yy,delta);z[q]=vec2<f32>(csum*cos(0.5*(x+yy)),ssum*sin(0.5*(x-yy)));pref[q+1u]=gr_mul(pref[q],f[q]);cross[q+1u]=gr_mul(cross[q],f[q])+g[q]*gr_mul(z[q],pref[q]);}
  if(!backward){var suffix=one;for(var v=n;v>0u;v--){let q=v-1u;y[q]+=2.0*gr_mul(gr_mul(gr_conj(coef[j]),coef[k]),gr_mul(z[q],gr_mul(pref[q],suffix))).x;suffix=gr_mul(suffix,f[q]);}}
  else {
   gc[j]+=2.0*gr_mul(coef[k],cross[n]);gc[k]+=2.0*gr_mul(coef[j],gr_conj(cross[n]));var gp=vec2<f32>(0.0);var gh=2.0*gr_mul(coef[j],gr_conj(coef[k]));
   for(var v=n;v>0u;v--){let q=v-1u;let x=select(a[q],t[q],j!=0u);let yy=select(a[q],t[q],k!=0u);let sd=sin(0.5*(x-yy));let cd=cos(0.5*(x-yy));let ss=sin(0.5*(x+yy));let cs=cos(0.5*(x+yy));
    let gf=gr_mul(gr_conj(pref[q]),gp)+gr_mul(gr_conj(cross[q]),gh);let gz=g[q]*gr_mul(gr_conj(pref[q]),gh);
    let dx=dot(gf,vec2<f32>(-0.5*cdlt*sd,-0.5*sdlt*cs))+dot(gz,vec2<f32>(-0.5*csum*ss,0.5*ssum*cd));
    let dy=dot(gf,vec2<f32>(0.5*cdlt*sd,-0.5*sdlt*cs))+dot(gz,vec2<f32>(-0.5*csum*ss,-0.5*ssum*cd));
    if(j==0u){da[q]+=dx;}else{dw[q]+=dx;}if(k==0u){da[q]+=dy;}else{dw[q]+=dy;}
    let dd=dot(gf,vec2<f32>(-0.5*sdlt*cd,-0.5*cdlt*ss));let ds=dot(gz,vec2<f32>(-0.5*ssum*cs,0.5*csum*sd));gd[j]+=ds-dd;gd[k]+=ds+dd;
    gp=gr_mul(gr_conj(f[q]),gp)+g[q]*gr_mul(gr_conj(z[q]),gh);gh=gr_mul(gh,gr_conj(f[q]));
   }
  }
 }}
 if(!backward){for(var q=0u;q<n;q++){if(side==1u){variance[b*n+q]=f32(y[q]);}else{output[b*n+q]=f32(y[q]);}}return;}
 for(var j=0u;j<rank;j++){for(var r=gr_birth(j);r<T;r++){dw[n+2u*r+1u]+=gd[j];}}
 for(var v=T;v>0u;v--){let r=v-1u;let phase=gr_phase(gr_weight(n+2u*r,0u));let gs=gr_mul(gr_conj(phase-one),gc[r+1u]);dw[n+2u*r]+=dot(gc[r+1u],gr_i(gr_mul(phase,source[r])));
  for(var j=0u;j<=r;j++){let delta=time[r]-time[gr_birth(j)];let cdlt=cos(0.5*delta);let sdlt=sin(0.5*delta);
   for(var q=0u;q<n;q++){f[q]=gr_overlap(t[q],select(a[q],t[q],j!=0u),delta);pref[q+1u]=gr_mul(pref[q],f[q]);}
   gc[j]+=gr_mul(gr_conj(pref[n]),gs);let gov=gr_mul(gr_conj(coef[j]),gs);var suffix=one;var dd=0.0;
   for(var vq=n;vq>0u;vq--){let q=vq-1u;let gf=gr_mul(gr_conj(gr_mul(pref[q],suffix)),gov);suffix=gr_mul(suffix,f[q]);let x=t[q];let yy=select(a[q],t[q],j!=0u);let sd=sin(0.5*(x-yy));let cd=cos(0.5*(x-yy));let cs=cos(0.5*(x+yy));let ss=sin(0.5*(x+yy));
    dw[q]+=dot(gf,vec2<f32>(-0.5*cdlt*sd,-0.5*sdlt*cs));let dy=dot(gf,vec2<f32>(0.5*cdlt*sd,-0.5*sdlt*cs));if(j==0u){da[q]+=dy;}else{dw[q]+=dy;}dd+=dot(gf,vec2<f32>(-0.5*sdlt*cd,-0.5*cdlt*ss));}
   for(var t0=gr_birth(j);t0<r;t0++){dw[n+2u*t0+1u]+=dd;}
  }
 }
 for(var q=0u;q<n;q++){let x=tanh(f32(input[b*n+q]));output[b*n+q]=f32(da[q]*3.141592653589793*(1.0-x*x));}
 for(var q=0u;q<stride;q++){variance[b*stride+q]=f32(dw[q]);}
}
@compute @workgroup_size(256) fn grover_forward(@builtin(global_invocation_id) id:vec3<u32>){let b=index(id);if(b<p.rows){gr_evaluate(b,0u,false,false);}}
@compute @workgroup_size(256) fn grover_forward_pair(@builtin(global_invocation_id) id:vec3<u32>){let i=index(id);if(i<2u*p.rows){gr_evaluate(i%p.rows,i/p.rows,true,false);}}
@compute @workgroup_size(256) fn grover_backward(@builtin(global_invocation_id) id:vec3<u32>){let b=index(id);if(b<p.rows){gr_evaluate(b,0u,false,true);}}
@compute @workgroup_size(256) fn grover_weight_grad(@builtin(global_invocation_id) id:vec3<u32>){let q=index(id);let stride=p.cols+2u*gr_rounds();if(q>=stride){return;}var sum=0.0;for(var b=0u;b<p.rows;b++){sum+=f32(input[b*stride+q]);}gradients[q]+=f32(sum);}
@compute @workgroup_size(256) fn grover_weight_grad_pair(@builtin(global_invocation_id) id:vec3<u32>){let q=index(id);let stride=p.cols+2u*gr_rounds();if(q>=stride){return;}var a=0.0;var b=0.0;for(var row=0u;row<p.rows;row++){a+=f32(input[row*stride+q]);b+=f32(auxiliary[row*stride+q]);}weights[q]+=f32(a);gradients[q]+=f32(b);}
