import json, pathlib, re, subprocess, sys
exe, fixture = sys.argv[1:3]
def run(args, code=0):
    p = subprocess.run([exe, '--no-live'] + args, capture_output=True, text=True, timeout=30)
    assert p.returncode == code, (args, p.returncode, p.stdout, p.stderr)
    assert '\x1b' not in p.stdout, 'plain output contains terminal escapes'
    return p
help_text = run(['--help']).stdout
for flag in ['--block-conflict-budget', '--sampling-backend', '--interactive', '--max-search-nodes', '--dd-work-nodes', '--shot-batch']:
    assert flag in help_text
for args in [ ['--size','0'], ['--size','257'], ['--size','4','--box-rows','0'], ['--size','9','--box-rows','2'], ['--refresh-ms','0'], ['--shot-batch','0'], ['--delay-ms','5001'], ['--sweeps','11'], ['--layers','0'], ['--layers','5'], ['--shots','-1'], ['--sampling-backend','unknown'], ['--block-conflict-budget','nan'], ['--block-conflict-budget','1.01'], ['--blanks','82','--size','9'], ['--seed','18446744073709551616'], ['--puzzle','0','--blanks','1'], ['--not-an-option','1'], ['--seed'] ]:
    run(args,1)
fixture_data=json.loads(pathlib.Path(fixture).read_text())
for n in [1,4,6,9,16,36]:
    args=['--size',str(n),'--seed','42','--blanks','0','--block-cells','9999999999999999999999999999999999','--interactive']
    out=run(args).stdout
    assert 'valid=true' in out and 'matches_generated_solution=true' in out
    assert 'No quantum circuit executed' in out
    rows=out.split('cells\n',1)[1].split('Sudoku:',1)[0]
    expected=next(g['solution'] for g in fixture_data['generation'] if g['n']==n and g['seed']=='42')
    assert list(map(int,rows.split()))==expected
out=run(['--size','4','--seed','42','--blanks','16','--block-cells','2','--block-qubits','4','--proposal-rounds','3','--max-search-nodes','1000']).stdout
assert 'search_nodes=4 backtracks=0 qaoa_blocks=3' in out and 'valid=true' in out
for backend in ['dd','walsh','auto']:
    out=run(['--size','4','--seed','42','--blanks','8','--block-cells','0','--shots','128','--sweeps','0','--sampling-backend',backend,'--proposal-rounds','2']).stdout
    assert 'valid=true' in out and 'candidate=2 probability=0.171875000' in out
out=run(['--size','4','--seed','42','--blanks','8','--block-cells','0','--shots','0','--proposal-rounds','1']).stdout
assert 'exact enumeration' in out and 'valid=true' in out
p=run(['--size','4','--seed','42','--blanks','16','--max-search-nodes','0'],1)
assert 'solution existence is unknown' in p.stderr and 'evaluation_batches=0' in p.stdout
for case in fixture_data['cli_cases']:
    out=run(case['args']).stdout
    assert re.search(r'search_nodes=[^\n]+',out)[0]==case['stats']
    prefix=out.split('valid=',1)[0].splitlines()
    assert list(map(int,' '.join(prefix[-case['n']:]).split()))==case['board']
    assert f"matches_generated_solution={case['matches']}" in out
print('Sudoku CLI options, errors, generated grids, exact/shot modes, search budget and Rust 6/9/16 end-to-end solutions passed')

# Same work as the Rust 36x36/600-blank performance regression, not a solve-time claim.
p=run(['--size','36','--blanks','600','--seed','42','--refresh-ms','1','--proposal-rounds','4','--max-search-nodes','8'],1)
assert 'search_nodes=8 backtracks=5 qaoa_blocks=8 qaoa_retries=2 block_reductions=32 stagnation_reductions=32 fine_restarts=0 block_growths=0 evaluation_batches=42' in p.stdout
assert 'solution existence is unknown' in p.stderr
