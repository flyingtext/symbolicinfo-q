// QLM Hamming-shell contraction: RY product -> CX chain, smooth distance phase,
// and reflection about the prepared state, floor(sqrt(Q)) times. Dual arithmetic
// differentiates the same contraction, including preparation-dependent reflection.
// Composed with the resident model's common buffer/layout WGSL prelude.
fn dm(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{return vec2<f32>(a.x*b.x,a.y*b.x+a.x*b.y);}
fn dv(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{return vec2<f32>(a.x/b.x,(a.y*b.x-a.x*b.y)/(b.x*b.x));}
fn ds(a:vec2<f32>)->vec2<f32>{return vec2<f32>(sin(a.x),cos(a.x)*a.y);}
fn dc(a:vec2<f32>)->vec2<f32>{return vec2<f32>(cos(a.x),-sin(a.x)*a.y);}
fn cm(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{return vec4<f32>(dm(a.xy,b.xy)-dm(a.zw,b.zw),dm(a.xy,b.zw)+dm(a.zw,b.xy));}
fn scale(a:vec4<f32>,b:vec2<f32>)->vec4<f32>{return vec4<f32>(dm(a.xy,b),dm(a.zw,b));}
@compute @workgroup_size(64) fn hamming(@builtin(global_invocation_id) id:vec3<u32>){
 let i=ix(id);let input_backward=p(27u)==3u;let backward=p(27u)>=2u;let width=select(select(1u,q()+1u,backward),q(),input_backward);if(i>=p(0u)*width){return;}let r=i/width;let parameter=i%width;let a=row(r);let n=q();
 var fw:array<vec2<f32>,@FORWARD@>;var pzero:array<vec2<f32>,@Q@>;var pone:array<vec2<f32>,@Q@>;fw[0]=vec2<f32>(1.0,0.0);
 for(var k=0u;k<n;k++){
  var theta=vec2<f32>(data[a+k],0.0);if(p(27u)!=0u){let t=tanh(data[a+control()+k]);theta.x+=0.2*t;if(backward && parameter==k){theta.y=select(0.2*(1.0-t*t),1.0,input_backward);}}
  let sn=ds(theta*0.5);let cs=dc(theta*0.5);let norm=dm(sn,sn)+dm(cs,cs);pzero[k]=dv(dm(cs,cs),norm);pone[k]=dv(dm(sn,sn),norm);
  let prev=k*(k+1u);let next=(k+1u)*(k+2u);
  for(var dist=0u;dist<=k;dist++){fw[next+2u*(dist+1u)]+=dm(fw[prev+2u*dist],pzero[k])+dm(fw[prev+2u*dist+1u],pone[k]);fw[next+2u*dist+1u]+=dm(fw[prev+2u*dist],pone[k])+dm(fw[prev+2u*dist+1u],pzero[k]);}
 }
 var mass:array<vec2<f32>,@SHELLS@>;var initial=vec2<f32>(0.0);let last=n*(n+1u);
 for(var dist=0u;dist<=n;dist++){mass[dist]=fw[last+2u*dist]+fw[last+2u*dist+1u];initial+=mass[dist];}
 var multiplier:array<vec4<f32>,@SHELLS@>;var oracle:array<vec4<f32>,@SHELLS@>;var strength=vec2<f32>(1.0,0.0);
 if(p(27u)!=0u){let t=tanh(data[a+control()+n]);strength.x+=0.5*t;if(backward && !input_backward && parameter==n){strength.y=0.5*(1.0-t*t);}}
 for(var dist=0u;dist<=n;dist++){mass[dist]=dv(mass[dist],initial);let similarity=f32(n-dist)/f32(n);let phase=strength*(3.141592653589793*similarity*similarity);oracle[dist]=vec4<f32>(dc(phase),ds(phase));multiplier[dist]=vec4<f32>(1.0,0.0,0.0,0.0);}
 for(var iteration=0u;iteration<@ROUNDS@u;iteration++){var mean=vec4<f32>(0.0);for(var dist=0u;dist<=n;dist++){multiplier[dist]=cm(multiplier[dist],oracle[dist]);mean+=scale(multiplier[dist],mass[dist]);}for(var dist=0u;dist<=n;dist++){multiplier[dist]=2.0*mean-multiplier[dist];}}
 var tail:array<vec2<f32>,@TAIL@>;var norm=vec2<f32>(0.0);
 for(var dist=0u;dist<=n;dist++){let z=multiplier[dist];let w=dm(z.xy,z.xy)+dm(z.zw,z.zw);tail[2u*dist]=w;tail[2u*dist+1u]=w;norm+=dm(mass[dist],w);}
 var gradient=0.0;
 for(var step=n;step>0u;step--){var z=vec2<f32>(0.0);let off=step*(step+1u);for(var dist=0u;dist<=step;dist++){z+=dm(fw[off+2u*dist],tail[2u*dist])-dm(fw[off+2u*dist+1u],tail[2u*dist+1u]);}z=dv(z,dm(norm,initial));
  if(backward){if(abs(z.x)<=1.0){gradient+=data[a+gq()+step-1u]*z.y;}}
  else{let dest=select(probe(),quantum(),p(27u)!=0u);data[a+dest+step-1u]=clamp(z.x,-1.0,1.0);}
  // Ascending in-place traversal reads only untouched larger-distance entries.
  for(var dist=0u;dist<step;dist++){let zero=tail[2u*(dist+1u)];let one=tail[2u*dist+1u];tail[2u*dist]=dm(pzero[step-1u],zero)+dm(pone[step-1u],one);tail[2u*dist+1u]=dm(pone[step-1u],zero)+dm(pzero[step-1u],one);}
 }if(backward){data[a+select(ga(),gtheta(),input_backward)+parameter]=gradient;}
}
