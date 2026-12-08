import math
import re
import subprocess
import sys
import struct

exe = sys.argv[1]
def run(args):
    return subprocess.run([exe, *args], text=True, capture_output=True, timeout=90)
def verify(text,n):
    nodes={int(i):(float(x),float(y)) for i,x,y in re.findall(r'city=(\d+) x=(\S+) y=(\S+)',text)}
    tour=list(map(int,re.search(r'^route=([\d,]+)$',text,re.M)[1].split(',')))
    assert len(nodes)==n and tour[0]==tour[-1]==0 and sorted(tour[:-1])==list(range(n))
    distance=sum(math.hypot(nodes[a][0]-nodes[b][0],nodes[a][1]-nodes[b][1]) for a,b in zip(tour,tour[1:]))
    final=float(re.search(r'final_distance=(\S+)',text)[1])
    assert math.isclose(distance,final,rel_tol=2e-5,abs_tol=1e-5),(distance,final)
    values=[float(re.search(r'initial_distance=(\S+)',text)[1])]+[float(v) for v in re.findall(r'iteration=\d+ distance=(\S+)',text)]
    assert all(b<=a+1e-5 for a,b in zip(values,values[1:]))
    assert final<=values[0]+1e-5 and 'valid=true' in text
base=['--cities','8','--iterations','4','--qubits','3','--depth','2','--shots','8','--seed','42']
r=run(base)
assert r.returncode==0,r.stderr
verify(r.stdout,8)
assert 'qubits=3 active_qubits=3' in r.stdout
r2=run(base)
assert r2.returncode==0,r2.stderr
assert r.stdout.split('elapsed_s=')[0]==r2.stdout.split('elapsed_s=')[0]
for n,iterations in [(1,2),(2,2),(3,2),(8,0)]:
    r=run(['--cities',str(n),'--iterations',str(iterations),'--qubits','1','--shots','1'])
    assert r.returncode==0,r.stderr
    verify(r.stdout,n)
for args in [['--cities','0'],['--cities','-1'],['--cities'],['--qubits','0'],['--qubits','-1'],['--qubits'],['--qubits','999999999999999999999999999999999'],['--shots','0'],['--depth','0'],['--unknown','1']]:
    r=run(args)
    assert r.returncode!=0,args
help_result=run(['--help'])
assert help_result.returncode==0 and '--qubits 4' in help_result.stdout and '--candidates' not in help_result.stdout
legacy=run(['--candidates','8'])
assert legacy.returncode!=0 and 'replaced by --qubits' in legacy.stderr
for q in [1,4,5,16]:
    result=run(['--qubits',str(q),'--iterations','0','--cities','2'])
    assert result.returncode==0,result.stderr
    assert f'qubits={q} active_qubits=0' in result.stdout
    verify(result.stdout,2)
default=run(['--iterations','0','--cities','2'])
assert default.returncode==0 and 'qubits=4 active_qubits=0 pair_window=0' in default.stdout
print('TSP visits, closed-tour distance, monotonicity, reproducibility, edge cases and CLI validation passed')

# Explicit solver modes must use distinct execution paths and retain valid routes.
for mode in ['qaoa','classical','hybrid']:
    r=run(base+['--solver',mode])
    assert r.returncode==0,r.stderr
    verify(r.stdout,8)
    assert 'solver='+mode in r.stdout
    q=int(re.search(r'quantum_batches=(\d+)',r.stdout)[1])
    c=int(re.search(r'classical_passes=(\d+)',r.stdout)[1])
    assert (q>0)==(mode!='classical')
    assert (c>0)==(mode!='qaoa')
    again=run(base+['--solver',mode])
    assert again.returncode==0 and r.stdout.split('elapsed_s=')[0]==again.stdout.split('elapsed_s=')[0]
assert run(['--solver','invalid']).returncode!=0
r=run(base+['--solver','classical','--iterations','100','--shots','0','--depth','0','--qubits','0'])
assert r.returncode==0,r.stderr
verify(r.stdout,8)
assert 'local_optimum_checked=true' in r.stdout

# Independently check the declared local optimum using Python Euclidean distances.
nodes={int(i):(float(x),float(y)) for i,x,y in re.findall(r'city=(\d+) x=(\S+) y=(\S+)',r.stdout)}
tour=list(map(int,re.search(r'^route=([\d,]+)$',r.stdout,re.M)[1].split(',')))[:-1]
def cost(t):
    return sum(math.dist(nodes[a],nodes[b]) for a,b in zip(t,t[1:]+t[:1]))
value=cost(tour)
for i in range(1,len(tour)):
    for j in range(1,len(tour)):
        t=tour.copy();city=t.pop(i);t.insert(j,city)
        assert cost(t)>=value-1e-4
        t=tour.copy();t[i],t[j]=t[j],t[i]
        assert cost(t)>=value-1e-4
        if i<j:
            t=tour[:i]+tour[i:j+1][::-1]+tour[j+1:]
            assert cost(t)>=value-1e-4
# Compare one optimized pass with a brute-force full-route neighborhood oracle.
for seed in [1,7,42,91]:
    args=(['--cities','8'] if 'tsp'=='tsp' else ['--customers','8','--vehicles','3'])
    result=run(args+['--seed',str(seed),'--solver','classical','--iterations','1'])
    assert result.returncode==0,result.stderr
    if 'tsp'=='tsp':
        points={int(i):(float(x),float(y)) for i,x,y in re.findall(r'city=(\d+) x=(\S+) y=(\S+)',result.stdout)}
        routes=[list(range(1,8))];demands={i:0 for i in points};capacity=0
    else:
        data=re.findall(r'customer=(\d+) x=(\S+) y=(\S+) demand=(\d+)',result.stdout)
        points={int(i):(float(x),float(y)) for i,x,y,d in data}
        demands={int(i):int(d) for i,x,y,d in data}
        capacity=int(re.search(r'capacity=(\d+)',result.stdout)[1])
        routes=[list(range(a+1,9,3)) for a in range(3)]
    def score(rs):
        return sum(math.dist(points[a],points[b]) for t in rs for a,b in zip([0]+t,t+[0]))
    costs=[score(routes)]
    def inspect(rs):
        if all(sum(demands[c] for c in t)<=capacity for t in rs):costs.append(score(rs))
    for a,route in enumerate(routes):
        for i in range(len(route)):
            for j in range(i+1,len(route)):
                rs=[t.copy() for t in routes];rs[a][i:j+1]=reversed(rs[a][i:j+1]);inspect(rs)
            for b,other in enumerate(routes):
                for j in range(len(other)):
                    rs=[t.copy() for t in routes];rs[a][i],rs[b][j]=rs[b][j],rs[a][i];inspect(rs)
                removed=[t.copy() for t in routes];city=removed[a].pop(i)
                for j in range(len(removed[b])+1):
                    rs=[t.copy() for t in removed];rs[b].insert(j,city);inspect(rs)
    actual=float(re.search(r'final_distance=(\S+)',result.stdout)[1])
    assert math.isclose(actual,min(costs),rel_tol=2e-5,abs_tol=1e-4),(seed,actual,min(costs))

# A large requested register must not allocate an exponential candidate table.
for q in [20,30,80]:
    result=run(['--qubits',str(q),'--iterations','1','--shots','4'])
    assert result.returncode==0,result.stderr
    verify(result.stdout,20)
    assert f'qubits={q} active_qubits=9' in result.stdout
    assert int(re.search(r'moves_evaluated=(\d+)',result.stdout)[1])<=4
    assert int(re.search(r'phase_terms=(\d+)',result.stdout)[1])<=60

# Local pairing windows and the legacy global pairing both preserve tours.
for window in [0,2,4,8,100]:
    result=run(base+['--pair-window',str(window),'--timings'])
    assert result.returncode==0,result.stderr
    verify(result.stdout,8)
    assert 'compile_s=' in result.stdout and 'sample_s=' in result.stdout
for value in ['1','3','-1']:
    assert run(['--pair-window',value]).returncode!=0
# Exercise window boundaries on a genuinely active 50-qubit register.
result=run(['--cities','101','--qubits','50','--iterations','4','--shots','2'])
assert result.returncode==0,result.stderr
verify(result.stdout,101)
assert 'active_qubits=50' in result.stdout
assert int(re.search(r'moves_evaluated=(\d+)',result.stdout)[1])<=8

# Geographic preference is configurable without changing validity or capacities.
for percent in [0,75,100]:
    result=run(base+['--pair-near-percent',str(percent)])
    assert result.returncode==0,result.stderr
    verify(result.stdout,8)
    assert f'pair_near_percent={percent}' in result.stdout
for value in ['101','-1','999999999999999999999999999999999']:
    assert run(['--pair-near-percent',value]).returncode!=0
