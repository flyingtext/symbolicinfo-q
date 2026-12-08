OPENQASM 2.0;
include "qelib1.inc";
// user gates, parameters, broadcast, barrier, two registers
gate entangle(theta) a,b { ry(theta) a; cx a,b; }
gate ghz3 a,b,c { h a; cx a,b; cx b,c; }
qreg q[3];
qreg anc[1];
creg c[3];
creg flag[1];
reset q;
ghz3 q[0],q[1],q[2];
barrier q;
entangle(pi/2) anc[0], q[2];
u3(pi, 0, pi) anc[0];
rz(-pi/4 + 2*0.125*pi) q;
measure q -> c;
measure anc[0] -> flag[0];
