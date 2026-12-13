"""CPU source/closure tests; imported observer CLI and host probes never run."""
import ast
from pathlib import Path
import time
import math
from types import SimpleNamespace

import pytest

from tools.pq_profile_artifact import profile_digest_owner, validate_netdata_window
import json

SOURCE=Path(__file__).resolve().parents[1]/'tools/pq_row_profile_observer.py'


def test_readiness_follows_target_check_and_collection_start():
    tree=ast.parse(SOURCE.read_text())
    starts=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and isinstance(n.func.value,ast.Name) and n.func.value.id=='nd' and n.func.attr=='start']
    target_checks=[n.lineno for n in tree.body if isinstance(n,ast.If) and 'find_target' in ast.unparse(n.test)]
    ready=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
           and n.func.attr in ('write_text','replace') and 'ready.json' in ast.unparse(n)]
    assert starts and target_checks and ready
    assert min(ready)>max(starts+target_checks), 'readiness precedes observation initialization'


def test_missing_netdata_is_not_silently_qualified(tmp_path):
    tree=ast.parse(SOURCE.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name in ('collect_netdata','finish_netdata')]
    errors=[];events=[];calls=[]
    def fail(*args):
        calls.append(args)
        raise OSError('required series unavailable')
    joined=[]
    space={'time':time,'previous_netdata':int(time.time())-5,
           'charts':{'sparky':['power'],'sparklina':['power']},
           'nd':SimpleNamespace(stop=lambda timeout:joined.append(timeout), is_alive=lambda:False),
           'netdata':fail,'event':lambda *a,**kw:events.append((a,kw)),'out':tmp_path,
           'window_padding':2,
           'telemetry_errors':errors,'collection_ready':SimpleNamespace(set=lambda:None),
           'json':__import__('json'),'urllib':__import__('urllib.parse')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(SOURCE),'exec'),space)
    space['collect_netdata']()
    space['finish_netdata']()
    assert joined==[90]
    assert len(calls)==4, 'fixture must reach both hosts in initial and final collection'
    assert errors, 'collector swallowed required series failures and could return success'


def test_readiness_publication_is_atomic():
    tree=ast.parse(SOURCE.read_text())
    direct=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr=='write_text' and 'ready.json' in ast.unparse(n.func.value)]
    assert not direct, 'partial ready JSON is visible to workload launcher'


@pytest.mark.parametrize('damage', ['null_only','stale','malformed','nonfinite','missing_labels'])
def test_successful_but_unmeasured_netdata_refuses(tmp_path, damage):
    tree=ast.parse(SOURCE.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name == 'collect_netdata']
    payload={'labels':['time','power'], 'data':[[99,42.0]]}
    if damage=='null_only': payload['data']=[[99,None]]
    elif damage=='stale': payload['data']=[[0,42.0]]
    elif damage=='malformed': payload['data']=[[99]]
    elif damage=='nonfinite': payload['data']=[[99,float('nan')]]
    else: payload.pop('labels')
    errors=[]
    space={'time':SimpleNamespace(time=lambda:100),'previous_netdata':95,
           'validate_netdata_window':validate_netdata_window,
           'charts':{'sparky':['power'],'sparklina':['power']},
           'netdata':lambda *args:payload,
           'event':lambda *a,**kw:None,'out':tmp_path,'telemetry_errors':errors,
           'collection_ready':SimpleNamespace(set=lambda:None),'math':math,'window_padding':2,
           'json':__import__('json'),'urllib':__import__('urllib.parse')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(SOURCE),'exec'),space)
    space['collect_netdata']()
    assert errors, 'unmeasured successful Netdata response was accepted'


@pytest.mark.parametrize('partial_null', [False,True])
@pytest.mark.parametrize('sample_time,padding', [(99,2),(89,20)])
def test_fresh_finite_netdata_is_a_real_positive(tmp_path, partial_null, sample_time, padding):
    tree=ast.parse(SOURCE.read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name == 'collect_netdata']
    payload={'labels':['time','power'], 'data':[[sample_time,42.0]]}
    if partial_null:
        payload['data'].append([99.5,None])
    errors=[]
    space={'time':SimpleNamespace(time=lambda:100),'previous_netdata':95,
           'validate_netdata_window':validate_netdata_window,
           'charts':{'sparky':['power'],'sparklina':['power']},
           'netdata':lambda *args:payload,
           'event':lambda *a,**kw:None,'out':tmp_path,'telemetry_errors':errors,
           'collection_ready':SimpleNamespace(set=lambda:None),'math':math,'window_padding':padding,
           'profile_digests':profile_digest_owner(),'urllib':__import__('urllib.parse')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(SOURCE),'exec'),space)
    space['collect_netdata']()
    assert not errors, errors
    assert (tmp_path/'netdata-sparky.jsonl').read_text()
    assert (tmp_path/'netdata-sparklina.jsonl').read_text()


def test_netdata_whole_second_samples_fit_a_fractional_window():
    data={'labels':['time','power'], 'data':[[s,1.0] for s in range(100,112)]}
    try:
        validate_netdata_window(data, after=100.4, before=110.6)
        refusal=None
    except RuntimeError as error:
        refusal=str(error)
    assert refusal is None, refusal


@pytest.mark.parametrize('stamp', [99, 112])
def test_netdata_sample_beyond_the_whole_second_window_refuses(stamp):
    data={'labels':['time','power'], 'data':[[stamp,1.0]]}
    with pytest.raises(RuntimeError, match='outside its requested window'):
        validate_netdata_window(data, after=100.4, before=110.6)


@pytest.mark.parametrize('seen,alive,done,expected', [
    (False,False,False,False), (True,True,False,False),
    (True,False,False,False), (True,False,True,True)])
def test_observer_waits_for_workload_completion(seen, alive, done, expected):
    tree=ast.parse(SOURCE.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='profile_target_finished')
    space={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(SOURCE),'exec'),space)
    assert space['profile_target_finished'](seen,alive,done) is expected


@pytest.mark.parametrize('seen,alive', [(False,False),(True,True)])
def test_observer_refuses_unobserved_or_live_completed_workload(seen, alive):
    tree=ast.parse(SOURCE.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='profile_target_finished')
    space={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(SOURCE),'exec'),space)
    with pytest.raises(RuntimeError,match='completion does not match'):
        space['profile_target_finished'](seen,alive,True)


def test_observer_refuses_multiple_matching_targets():
    tree = ast.parse(SOURCE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'find_target')
    matching = {'21'}
    space = {
        'os': SimpleNamespace(listdir=lambda path: ['self', '21', '34', '55']),
        'matches': matching.__contains__,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), 'exec'), space)
    find_target = space['find_target']
    pid = find_target()
    assert type(pid) is int and pid == 21
    matching.add('34')
    with pytest.raises(RuntimeError) as error:
        find_target()
    assert str(error.value) == 'ambiguous matching row PIDs: [21, 34]'


# --- Moved from tests/test_observer_join_timeout_1367.py (#6031). ---
# Exercise the actual shutdown helper without launching a host observer.

def test_join_timeout_stays_failed_after_late_sampler_retirement():
    source = Path(__file__).resolve().parents[1] / "tools/pq_row_profile_observer.py"
    tree = ast.parse(source.read_text())
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "finish_netdata")
    states = iter([True, False])
    joined, collected, errors, events = [], [], [], []
    sampler = SimpleNamespace(
        stop=lambda timeout: joined.append(timeout),
        is_alive=lambda: next(states))
    space = {"nd": sampler, "collect_netdata": lambda: collected.append(True),
             "telemetry_errors": errors,
             "event": lambda *args, **kwargs: events.append((args, kwargs))}
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[helper], type_ignores=[])), str(source), "exec"), space)
    space["finish_netdata"]()
    assert joined == [90]
    assert not collected, "final collection raced a still-live periodic tick"
    assert not sampler.is_alive()  # retires while the caller cleans up py-spy
    assert errors, "late retirement erased the missing final telemetry window"


# --- moved from test_profile_observer_portable_1899.py -----------------------------
# Extract only the pure endpoint dispatcher; no host probes are executed.

def test_actual_observer_reads_its_own_host_locally():
    source=Path(__file__).resolve().parents[1]/'tools/pq_row_profile_observer.py'
    tree=ast.parse(source.read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='netdata')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read(self): return b'{"from":"local"}'
    calls=[]
    space={'local_host':'sparky','json':json,'shlex':__import__('shlex'),
       'urllib':SimpleNamespace(request=SimpleNamespace(urlopen=lambda *a,**kw:Response())),
       'command':lambda args,**kw:calls.append(args) or '{"from":"remote"}'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(source),'exec'),space)
    assert space['netdata']('sparky','charts')=={'from':'local'}
    assert calls==[], 'observer mislabels local power/Netdata on portable sparky execution'
    assert space['netdata']('sparklina','charts')=={'from':'remote'}
    assert calls[0][0]=='ssh' and 'sparklina' in calls[0]
