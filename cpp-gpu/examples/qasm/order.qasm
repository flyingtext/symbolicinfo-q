// x on q[0] only: expected outcome "01" (c[1] c[0])
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[0];
measure q -> c;
