import math
import re
import subprocess
import sys

exe = sys.argv[1]
base = ['--customers', '8', '--vehicles', '2', '--iterations', '3', '--qubits', '3', '--shots', '8', '--seed', '42']
def run(args):
    return subprocess.run([exe, *args], text=True, capture_output=True, timeout=90)
def verify(text):
    cap = int(re.search(r'capacity=(\d+)', text)[1])
    nodes = {int(i): (float(x), float(y), int(d)) for i,x,y,d in re.findall(r'customer=(\d+) x=(\S+) y=(\S+) demand=(\d+)',text)}
    seen=[]
    total=0
    routes=re.findall(r'vehicle=(\d+) load=(\d+) route=([\d,]+)',text)
    assert len(routes)==2
    for _,load,route in routes:
        ids=list(map(int,route.split(',')))
        assert ids[0]==ids[-1]==0 and 0 not in ids[1:-1]
        seen.extend(ids[1:-1])
        assert sum(nodes[i][2] for i in ids)==int(load)<=cap
        total+=sum(math.hypot(nodes[a][0]-nodes[b][0],nodes[a][1]-nodes[b][1]) for a,b in zip(ids,ids[1:]))
    assert sorted(seen)==list(range(1,9))
    final=float(re.search(r'final_distance=(\S+)',text)[1])
    assert math.isclose(total,final,rel_tol=2e-5)
    values=[float(re.search(r'initial_distance=(\S+)',text)[1])]+[float(v) for v in re.findall(r'iteration=\d+ distance=(\S+)',text)]
    assert all(b<=a+1e-5 for a,b in zip(values,values[1:]))
    assert final<=values[0]+1e-5
    assert 'valid=true' in text
r=run(base)
assert r.returncode==0,r.stderr
verify(r.stdout)
r2=run(base)
assert r2.returncode==0,r2.stderr
assert r.stdout.split('elapsed_s=')[0]==r2.stdout.split('elapsed_s=')[0]
for args in [['--customers','0'],['--vehicles','0'],['--qubits','0'],['--shots','0'],['--depth','0'],['--seed','-1'],['--customers','8','--vehicles','2','--capacity','1'],['--customers']]:
    r=run(args)
    assert r.returncode!=0,args
r=run(['--customers','1','--vehicles','1','--iterations','1','--qubits','1','--shots','1'])
assert r.returncode==0 and 'valid=true' in r.stdout,r.stderr
print('VRP routes, distances, capacity, reproducibility and CLI validation passed')

# Explicit solver modes must use distinct execution paths and retain valid routes.
for mode in ['qaoa','classical','hybrid']:
    r=run(base+['--solver',mode])
    assert r.returncode==0,r.stderr
    verify(r.stdout)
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
verify(r.stdout)
assert 'local_optimum_checked=true' in r.stdout

# Independently check the declared local optimum using Python Euclidean distances.
nodes={int(i):(float(x),float(y),int(d)) for i,x,y,d in re.findall(r'customer=(\d+) x=(\S+) y=(\S+) demand=(\d+)',r.stdout)}
cap=int(re.search(r'capacity=(\d+)',r.stdout)[1])
routes=[list(map(int,t.split(',')))[1:-1] for t in re.findall(r'route=([\d,]+)',r.stdout)]
def cost(rs):
    return sum(math.dist(nodes[a][:2],nodes[b][:2]) for t in rs for a,b in zip([0]+t,t+[0]))
value=cost(routes)
def check(rs):
    if all(sum(nodes[c][2] for c in t)<=cap for t in rs):
        assert cost(rs)>=value-1e-4
for a,route in enumerate(routes):
    for i in range(len(route)):
        for j in range(i+1,len(route)):
            rs=[t.copy() for t in routes];rs[a][i:j+1]=reversed(rs[a][i:j+1]);check(rs)
        for b,other in enumerate(routes):
            for j in range(len(other)):
                rs=[t.copy() for t in routes];rs[a][i],rs[b][j]=rs[b][j],rs[a][i];check(rs)
            removed=[t.copy() for t in routes];city=removed[a].pop(i)
            for j in range(len(removed[b])+1):
                rs=[t.copy() for t in removed];rs[b].insert(j,city);check(rs)
# Compare one optimized pass with a brute-force full-route neighborhood oracle.
for seed in [1,7,42,91]:
    args=(['--cities','8'] if 'vrp'=='tsp' else ['--customers','8','--vehicles','3'])
    result=run(args+['--seed',str(seed),'--solver','classical','--iterations','1'])
    assert result.returncode==0,result.stderr
    if 'vrp'=='tsp':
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

for q in [20,30,80]:
    result=run(base+['--qubits',str(q),'--iterations','1','--shots','4'])
    assert result.returncode==0,result.stderr
    verify(result.stdout)
    assert int(re.search(r'active_qubits=(\d+)',result.stdout)[1])<=4
    assert int(re.search(r'moves_evaluated=(\d+)',result.stdout)[1])<=4
assert run(['--candidates','8']).returncode!=0
assert '--qubits 4' in run(['--help']).stdout

# Geographic preference is configurable without changing validity or capacities.
for percent in [0,75,100]:
    result=run(base+['--pair-near-percent',str(percent)])
    assert result.returncode==0,result.stderr
    verify(result.stdout)
    assert f'pair_near_percent={percent}' in result.stdout
for value in ['101','-1','999999999999999999999999999999999']:
    assert run(['--pair-near-percent',value]).returncode!=0
