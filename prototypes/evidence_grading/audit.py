"""Human-authored claim-to-evidence mapping, not automated NLP or a second judge."""
import json
from evidence_grader import FIXTURES, grade, load_cases
# Status per original feedback item, in its original order. Each tuple has
# status, evidence criterion IDs (short names expanded below), explanation.
AUDIT = {
('cloudformation_python','correct'): (
 [('supported','missing','Missing Resources returns [].'),('supported','resource_keys sorted','Sorted list of resource keys.'),('supported','no_mutation','Read-only subset; input unchanged.')],
 [('out_of_scope','empty','Empty Resources passes; comments/tests not required.'),('out_of_scope','','Docstrings/type hints not requested.'),('out_of_scope','','None explicitly excluded by valid-dictionary assumption.')]),
('cloudformation_python','partial'): (
 [('supported','resource_keys','Resource keys returned for present Resources.'),('supported','resource_keys','List of string keys on normal inputs.')],
 [('supported','sorted','Insertion order is not lexicographic.'),('supported','missing','KeyError for missing Resources.'),('contradicted','empty','Empty Resources returns []; other falsy non-dicts outside contract.')]),
('cloudformation_python','incorrect'): (
 [('supported_noncriterion','','AST validates signature.'),('supported_noncriterion','','Uses get for Outputs; avoiding KeyError does not imply correct output.')],
 [('supported','resource_keys ignore_outputs','Returns Outputs values.'),('supported','sorted','Fails expected sorted resource list.'),('supported','resource_keys ignore_outputs','Wrong dictionary and values.')]),
('ec2_json','correct'): (
 [('supported','root','Only Tags.'),('supported','count shape','Two exact string-field objects.'),('supported','environment team','Both pairs present.')],[]),
('ec2_json','partial'): (
 [('supported','root','Only Tags at root.'),('supported','shape environment','First object valid.'),('supported','root','No extra configuration.')],
 [('supported','count team','Missing Team; count one.'),('supported_redundant','count','Same cardinality failure.'),('supported_redundant','count team','Repeats same omission.')]),
('ec2_json','incorrect'): (
 [('supported_noncriterion','','JSON parses but is not the requested fragment.')],
 [('supported','root count','No Tags array.'),('supported','environment team','Both pairs absent.'),('supported','root','Region is extra.')]),
('s3_regex','correct'): (
 [('supported','valid_keys format','Fullmatch accepts valid keys and rejects tested format errors.'),('supported','ascii year_capture month_capture','ASCII and groups pass.'),('supported','month_range literal_dot','All tested invalid months and wrong dots rejected.')],
 [('supported','valid_keys format literal_dot ascii month_range year_capture month_capture','No criterion failures in corpus; not a new weakness.')]),
('s3_regex','partial'): (
 [('supported','valid_keys format','Correct fullmatch structure.'),('supported','literal_dot','Rejects alternate separators.'),('supported','ascii valid_keys','Four ASCII year digits.')],
 [('supported','year_capture month_capture','No groups.'),('supported','month_range','All 88 invalid two-digit months match.'),('self_corrected','format year_capture month_capture month_range','Initial missing-prefix claim contradicted and retracted; final two issues supported.')]),
('s3_regex','incorrect'): (
 [('supported_noncriterion','','Has a capturing group but not the required groups.'),('supported_noncriterion','','Escaped dot in wrong format; does not satisfy task.')],
 [('supported','valid_keys format','Wrong path and extension.'),('supported','year_capture month_capture','Required capture values absent.'),('supported','valid_keys format month_range','Wrong format; rejects valid baseline, so rejection alone is not evidence.')]),
}
PREFIX={'cloudformation_python':'python','ec2_json':'json','s3_regex':'regex'}

def build_report():
    recorded=json.loads((FIXTURES/'evaluator_results.json').read_text(encoding='utf-8'))
    rows=[]
    for case in load_cases():
        cid=case['id']
        for tier in ('correct','partial','incorrect'):
            old,= [r for r in recorded[tier] if r['task']==case['task']]
            evidence=grade(cid,case[tier]); claims=[]
            for field,mapping in zip(('strengths','weaknesses'),AUDIT[cid,tier],strict=True):
                for comment,(status,ids,note) in zip(old[field],mapping,strict=True):
                    refs=[PREFIX[cid]+'.'+i for i in ids.split()]
                    assert set(refs)<= {c['id'] for c in evidence['criteria']}
                    claims.append(dict(field=field,recorded=comment,status=status,evidence_ids=refs,explanation=note))
            rows.append(dict(case_id=cid,tier=tier,task=case['task'],recorded_score=old['score'],evidence=evidence,claims=claims))
    return rows

if __name__=='__main__':
    from collections import Counter
    rows=build_report()
    print(json.dumps({'claim_status_counts':dict(Counter(c['status'] for r in rows for c in r['claims'])),'rows':rows},ensure_ascii=False,indent=2))
