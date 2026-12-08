"""Regenerate independent reference fixtures (Python carrier + Qiskit 2.2.3).
Rust tests consume checked-in JSON; Python is not a runtime dependency.
"""
import sys, json, random, math, warnings
from pathlib import Path
warnings.filterwarnings('ignore', category=DeprecationWarning)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'legacy'/'python'))
from carrier import CPTCarrier, CarrierMap
from carrier.quantum import GATES
from carrier.fourier_gates import fourier_gate
import numpy as np
import qiskit
from qiskit.circuit import library as lib
from qiskit.quantum_info import Operator
OUT=Path(__file__).resolve().parents[1]/'tests/fixtures'
extras={
 'CX':lib.CXGate(), # Standard CNOT; legacy Python used controlled-iX.
 'sxdg':lib.SXdgGate(), 'csx':lib.CSXGate(), 'csxdg':lib.SXdgGate().control(),
 'dcx':lib.DCXGate(), 'iswap':lib.iSwapGate(), 'ecr':lib.ECRGate(),
 'rxx':lib.RXXGate(.29), 'ryy':lib.RYYGate(.29), 'rzz':lib.RZZGate(.29), 'rzx':lib.RZXGate(.29),
 'xx_plus_yy':lib.XXPlusYYGate(.29,-.51), 'xx_minus_yy':lib.XXMinusYYGate(.29,-.51),
 'cu1':lib.CU1Gate(.29), 'cu3':lib.CU3Gate(.29,-.51,.71),
 'rccx':lib.RCCXGate(), 'rc3x':lib.RC3XGate(), 'c3x':lib.C3XGate(),
 'c3sqrtx':lib.C3SXGate(), 'c4x':lib.C4XGate(),
}
def pair(z):return [float(z.real),float(z.imag)]
def apply(values,u,qs):
 out=np.zeros(len(values),dtype=complex)
 for k,v in enumerate(values):
  local=sum(((k>>q)&1)<<i for i,q in enumerate(qs))
  outside=k&~sum(1<<q for q in qs)
  for row,c in enumerate(u[:,local]):
   out[outside|sum(((row>>i)&1)<<q for i,q in enumerate(qs))]+=c*v
 return out
rng=random.Random(503)
values=np.array([complex(rng.uniform(-1,1),rng.uniform(-1,1))for _ in range(64)])
values/=np.linalg.norm(values)
fixtures=[]; matrices={}
for name in dict.fromkeys([*GATES, *extras]):
 if name in GATES and name != 'CX':
  na,nq=GATES[name];angles=[.29,-.51,.71,-.11][:na];qs=[5,0,3,1,4][:nq]
  # Independent reference uses actual original carrier execution.
  state=CPTCarrier(64,base=0).update(dict(enumerate(values))).compile(bits=6)
  getattr(state,name)(*angles,*qs)
  expected=[complex(state[k])for k in range(64)]
  # Local matrix from original carrier on basis states, preserving its phase convention.
  u=np.zeros((1<<nq,1<<nq),dtype=complex)
  for col in range(1<<nq):
   state=CPTCarrier(64).update({col:1}).compile(bits=nq)
   getattr(state,name)(*angles,*range(nq))
   for row in range(1<<nq):u[row,col]=state[row]
 else:
  gate=extras[name];angles=list(map(float,gate.params));qs=[5,0,3,1,4][:gate.num_qubits]
  u=Operator(gate).data;expected=apply(values,u,qs)
 matrices[name]=(u,angles,qs)
 fixtures.append(dict(name=name,angles=angles,qubits=qs,bits=6,input=list(map(pair,values)),expected=list(map(pair,expected)),matrix=[[pair(v)for v in row]for row in u]))
(OUT/'gates.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,cases=fixtures),indent=1)+'\n')
circuits=[]
for trial in range(12):
 v=values.copy();ops=[]
 for _ in range(18):
  name=rng.choice(list(matrices));u,angles,qs=matrices[name]
  v=apply(v,u,qs);ops.append(dict(name=name,angles=angles,qubits=qs))
 circuits.append(dict(bits=6,input=list(map(pair,values)),gates=ops,expected=list(map(pair,v))))
(OUT/'circuits.json').write_text(json.dumps(circuits,indent=1)+'\n')
spectral=[]
for trial in range(20):
 records={k:rng.randrange(-20,21)for k in range(0,16,2)}
 c=CPTCarrier(64,base=3 if trial%2 else None).update(records)
 ops=[]
 for _ in range(8):
  m=rng.randrange(16);v=rng.choice([2,-1,3]);op=rng.choice(['+','*','/'])
  c.modulate(m,v,op);ops.append(dict(mask=m,value=v,op=op))
  q=rng.randrange(4);c.flip(q);ops.append(dict(flip=q))
 compiled=c.compile(bits=4,consume=False,inplace=False)
 spectral.append(dict(records=records,base=3 if trial%2 else None,ops=ops,expected=[None if compiled.get(k) is None else pair(complex(compiled[k]))for k in range(16)]))
(OUT/'spectral.json').write_text(json.dumps(spectral,indent=1)+'\n')
packed=[]
for layout in ['variable','fixed','dense']:
 c=CPTCarrier(64)if layout=='variable'else CarrierMap(kw=12 if layout=='fixed'else 0,K=2,klo=-2)
 records={-2:2+3j,0:0,2:-13,7:.25}
 c.update(records)
 packed.append(dict(layout=layout,payload=str(c.read_register())))
(OUT/'packing.json').write_text(json.dumps(packed,indent=1)+'\n')
print('Wrote',len(fixtures),'gate,',len(circuits),'circuit and',len(spectral),'spectral cases')
