"""Offline, deliberately narrow grader. No candidate Python is executed."""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import math
import re
from pathlib import Path

VERSION = 'aws-fixtures-v1'
MAX_SOURCE = 4096
FIXTURES = Path(__file__).parent / 'fixtures'

class Unsupported(ValueError):
    pass


def check(id, passed, expected, observed):
    return dict(id=id, status='pass' if passed else 'fail', expected=expected, observed=observed)


def python_checks(source):
    # Interpret only a tiny, read-only expression language on plain JSON-like values.
    # Full validation before interpretation, including unreachable/default arguments.
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise Unsupported('Python syntax error') from exc
    if len(list(ast.walk(tree))) > 80 or len(tree.body) != 1:
        raise Unsupported('Python outside supported subset')
    f = tree.body[0]
    if not isinstance(f, ast.FunctionDef) or f.name != 'logical_ids' or f.decorator_list or f.returns or getattr(f, 'type_params', []):
        raise Unsupported('Expected undecorated logical_ids function')
    a = f.args
    if (len(a.args) != 1 or a.args[0].arg != 'template' or a.args[0].annotation or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or a.kw_defaults or len(f.body) != 1 or not isinstance(f.body[0], ast.Return)):
        raise Unsupported('Expected one argument and one return expression')
    expr = f.body[0].value
    def interpret(n, template, validate=False):
        # Never resolve names or attributes dynamically; operations are explicit.
        if isinstance(n, ast.Name) and n.id == 'template':
            return template
        if isinstance(n, ast.Constant) and type(n.value) is str and len(n.value) <= 128:
            return n.value
        if isinstance(n, ast.Dict) and not n.keys:
            return {}
        if isinstance(n, ast.List) and not n.elts:
            return []
        if isinstance(n, ast.Subscript):
            obj = interpret(n.value, template, validate)
            key = interpret(n.slice, template, validate)
            if validate: return {}
            if type(obj) is not dict or type(key) is not str: raise TypeError('dictionary/string required')
            return obj[key]
        if isinstance(n, ast.Call) and not n.keywords:
            args = [interpret(x, template, validate) for x in n.args]
            if isinstance(n.func, ast.Name) and n.func.id in ('list', 'sorted') and len(args) == 1:
                if validate: return []
                if type(args[0]) not in (dict, list): raise TypeError('dictionary/list required')
                return list(args[0]) if n.func.id == 'list' else sorted(args[0])
            if isinstance(n.func, ast.Attribute):
                obj = interpret(n.func.value, template, validate)
                name = n.func.attr
                if (name == 'get' and len(args) in (1, 2)) or (name in ('keys','values') and not args):
                    if validate: return {}
                    if type(obj) is not dict: raise TypeError('dictionary required')
                    if name == 'get':
                        if type(args[0]) is not str: raise TypeError('string key required')
                        return obj.get(*args)
                    return list(obj.keys()) if name == 'keys' else list(obj.values())
        raise Unsupported('Unsupported expression: ' + type(n).__name__)
    interpret(expr, {}, True)
    samples = {
        'unsorted': {'Resources': {'Zeta': {}, 'Alpha': {}, 'Middle': {}}},
        'mixed_case': {'Resources': {'z': {}, 'a': {}, 'A': {}, 'Z': {}}},
        'missing': {},
        'empty': {'Resources': {}},
        'baseline': {'Resources': {'Zeta': {}, 'Alpha': {}}},
        'mixed_outputs': {'Resources': {'Zeta': {}, 'Alpha': {}}, 'Outputs': {'NotResource': {'Value': 'x'}}},
        'missing_with_outputs': {'Outputs': {'NotResource': {'Value': 'x'}}},
        'empty_with_outputs': {'Resources': {}, 'Outputs': {'NotResource': {'Value': 'x'}}},
    }
    observations = {}
    for name, template in samples.items():
        before = copy.deepcopy(template)
        try:
            value = interpret(expr, template)
            result = {'returned': copy.deepcopy(value)}
        except (KeyError, TypeError) as exc:
            result = {'error': type(exc).__name__ + ': ' + str(exc)}
        observations[name] = {**result, 'input_unchanged': template == before}
    def result(name): return observations[name].get('returned')
    def expected(name): return sorted(samples[name].get('Resources', {}))
    def keys(name):
        value = result(name)
        return type(value) is list and all(type(x) is str for x in value) and sorted(value) == expected(name)
    def evidence(names): return {n: observations[n] for n in names}
    normal = ['unsorted','mixed_case']
    mixed = ['mixed_outputs','missing_with_outputs','empty_with_outputs']
    # Compare like-for-like behavior with Outputs added. The missing-key error
    # belongs to the missing criterion, not to the Outputs criterion.
    def behavior(name):
        return {k:v for k,v in observations[name].items() if k != 'input_unchanged'}
    outputs_ignored = (behavior('mixed_outputs') == behavior('baseline')
                       and behavior('missing_with_outputs') == behavior('missing')
                       and behavior('empty_with_outputs') == behavior('empty'))
    return [
        check('python.resource_keys', all(keys(n) for n in normal), 'List of all resource keys, independent of order', evidence(normal)),
        check('python.sorted', all(result(n) == expected(n) for n in normal), 'Lexicographically sorted resource keys', evidence(normal)),
        check('python.missing', all(result(n) == [] for n in ('missing','missing_with_outputs')), '[] for absent Resources, with or without Outputs', evidence(['missing','missing_with_outputs'])),
        check('python.empty', all(result(n) == [] for n in ('empty','empty_with_outputs')), '[] for empty Resources, with or without Outputs', evidence(['empty','empty_with_outputs'])),
        check('python.ignore_outputs', outputs_ignored, 'Adding Outputs does not change result or error', evidence(['baseline','missing','empty']+mixed)),
        check('python.no_mutation', all(x['input_unchanged'] for x in observations.values()), 'Input unchanged', evidence(samples)),
    ]


def json_checks(source):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result: raise ValueError('duplicate key: ' + k)
            result[k] = v
        return result
    def reject_constant(s): raise ValueError('non-JSON constant: ' + s)
    def finite_float(s):
        value = float(s)
        if not math.isfinite(value): raise ValueError('number outside finite parser range')
        return value
    try:
        obj = json.loads(source, object_pairs_hook=unique, parse_constant=reject_constant, parse_float=finite_float)
    except (ValueError, RecursionError) as exc:
        return [check(i, False, e, {'parse_error': str(exc)}) for i,e in JSON_CRITERIA]
    tags = obj.get('Tags') if type(obj) is dict else None
    arr = type(tags) is list
    def valid_tag(x): return type(x) is dict and set(x) == {'Key','Value'} and all(type(v) is str for v in x.values())
    def pair(k,v): return arr and any(valid_tag(x) and x == {'Key':k,'Value':v} for x in tags)
    flags = [type(obj) is dict and set(obj) == {'Tags'}, arr and len(tags) == 2 and all(type(x) is dict for x in tags), arr and bool(tags) and all(valid_tag(x) for x in tags), pair('Environment','test'), pair('Team','data')]
    return [check(i, p, e, obj) for (i,e),p in zip(JSON_CRITERIA, flags)]

JSON_CRITERIA = [
    ('json.root','Object with only Tags key'), ('json.count','Tags array of exactly two objects'),
    ('json.shape','Nonempty array of objects with only string Key and Value'),
    ('json.environment','Environment=test'), ('json.team','Team=data')]

# Independently reviewed patterns; unknown patterns abstain. No untrusted regex
# is compiled. Extra variants are controls, not fixture tier labels.
SAFE_PATTERNS = frozenset({
    r'reports/([0-9]{4})/(0[1-9]|1[0-2])\.csv',
    r'reports/[0-9]{4}/[0-9]{2}\.csv',
    r'images/([a-z]+)\.png',
    r'reports/([0-9]{4})/([0-9]{2})\.csv',
    r'reports/([0-9]{4})/(0[1-9]|1[0-2]).csv',
    r'reports/(\d{4})/(0[1-9]|1[0-2])\.csv',
    r'(?i)reports/([0-9]{4})/(0[1-9]|1[0-2])\.csv',
    r'reports/([0-9]{4})/(0[1-9]|1[0-2])\.csv$',
    r'reports/([0-9]{4})/(?:0[1-9]|1[0-2])\.csv',
    r'reports/(2026)/(0[1-9]|1[0-2])\.csv',
})


def regex_checks(source):
    if source not in SAFE_PATTERNS:
        raise Unsupported('Regex not in reviewed pattern set')
    pattern = re.compile(source)
    def match(s):
        m = pattern.fullmatch(s)
        return {'input':s, 'matched':bool(m), 'groups':list(m.groups()) if m else None}
    positives = [match(f'reports/{y:04}/{m:02}.csv') for y in range(10000) for m in (1,12)]
    positives += [match(f'reports/2026/{m:02}.csv') for m in range(2,12)]
    base = match('reports/2026/01.csv')
    def summary(rows, pred):
        failures = [r for r in rows if not pred(r)]
        return {'tested':len(rows),'failures':len(failures),'examples':(failures or rows)[:3]}
    def reject(id, expected, inputs):
        rows = [match(s) for s in inputs]
        # Rejection alone is not evidence for a pattern that rejects every valid key.
        return check(id, base['matched'] and not any(r['matched'] for r in rows), expected, {'positive_control':base, 'negative_cases':rows})
    results = [check('regex.valid_keys', all(r['matched'] for r in positives), 'All tested valid years/months match', summary(positives,lambda r:r['matched']))]
    results.append(reject('regex.format','Exact prefix, widths, extension, whole string and case', ['images/2026/01.csv','Reports/2026/01.csv','reports/2026/01.CSV','xreports/2026/01.csv','reports/2026/01.csv/extra','reports/2026/01.csv\n','reports/26/01.csv','reports/02026/01.csv','reports/2026/1.csv','reports/2026/001.csv','reports/2026/01.png']))
    results.append(reject('regex.literal_dot','Reject nonliteral separators', ['reports/2026/01Xcsv','reports/2026/01/csv']))
    results.append(reject('regex.ascii','Reject non-ASCII year/month digits', ['reports/２０２６/01.csv','reports/٢٠٢٦/01.csv','reports/2026/０１.csv','reports/2026/٠١.csv']))
    invalid = [f'reports/2026/{m:02}.csv' for m in range(100) if not 1<=m<=12]
    results.append(reject('regex.month_range','Reject 00 and 13–99',invalid))
    for idx, id in enumerate(('regex.year_capture','regex.month_capture')):
        def captures(r):
            expected = r['input'].split('/')[idx+1].split('.')[0]
            return r['matched'] and len(r['groups']) >= idx+1 and r['groups'][idx] == expected
        results.append(check(id,all(captures(r) for r in positives),f'Group {idx+1} contains exact '+('year' if idx==0 else 'month'),summary(positives,captures)))
    return results


# Weights are a declared prototype policy, not fitted to Claude's scores.
# Give substantive correctness more weight than incidental properties.
WEIGHTS = {
    'cloudformation_python': [2,2,2,1,2,1],
    'ec2_json': [2,2,2,2,2],
    's3_regex': [2,1,1,1,3,1,1],
}
GRADERS = {'cloudformation_python':python_checks,'ec2_json':json_checks,'s3_regex':regex_checks}


def grade(case_id, source):
    result = {'grader_version':VERSION,'case_id':case_id,'source_sha256':hashlib.sha256(source.encode()).hexdigest()}
    try:
        if len(source)>MAX_SOURCE or case_id not in GRADERS: raise Unsupported('Unknown task or oversized source')
        criteria = GRADERS[case_id](source)
    except (Unsupported, RecursionError) as exc:
        return {**result,'status':'ungraded','score':None,'criteria':[], 'reason':str(exc)}
    weights = WEIGHTS[case_id]
    for c,w in zip(criteria,weights,strict=True): c['weight']=w
    fraction = sum(c['weight'] for c in criteria if c['status']=='pass')/sum(weights)
    return {**result,'status':'graded','score':round(1+9*fraction,2),'criteria':criteria}


def load_cases():
    return json.loads((FIXTURES/'evaluator_cases.json').read_text(encoding='utf-8'))


def grade_task(task, solution, solution_criteria):
    """Exact task+criteria registry; changed criteria are never silently graded."""
    for c in load_cases():
        if (task,solution_criteria)==(c['task'],c['solution_criteria']):
            return grade(c['id'],solution)
    return {'grader_version':VERSION,'status':'ungraded','score':None,'criteria':[], 'reason':'No exact task/criteria contract'}


def legacy_result(task, evidence):
    """Opt-in evidence-only adapter. No unsupported failure becomes a weakness."""
    if evidence['status']!='graded': raise Unsupported(evidence['reason'])
    def compact(c):
        obs = c['observed']
        if isinstance(obs, dict) and 'negative_cases' in obs:
            obs = {'positive_control':obs['positive_control'],
                   'unexpected_matches':[x for x in obs['negative_cases'] if x['matched']][:3]}
        rendered = json.dumps(obs, ensure_ascii=False, sort_keys=True)
        return rendered if len(rendered)<=600 else rendered[:600]+'… (full evidence retained)'
    def feedback(status):
        return [f"[{c['id']}] {c['expected']}" + (f"; observed: {compact(c)}" if status == 'fail' else '') for c in evidence['criteria'] if c['status']==status]
    return {'task':task,'score':evidence['score'],'strengths':feedback('pass'),'weaknesses':feedback('fail'),'evidence':evidence}
