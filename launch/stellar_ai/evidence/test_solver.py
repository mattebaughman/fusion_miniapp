"""Boundary, identity, host provenance, cache and observed Tuesday regression checks for solver joins."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from solver import read_session, survey


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))


def main():
    with TemporaryDirectory() as tmp:
        root=Path(tmp);attempt=root/'attempt';run=attempt/'out';cache=root/'evidence'
        put(run/'run_record.json',{'run':{'slurm_job_id':'8'},'sim':'real','knobs':{'sim':{'device':'cuda'}},'devices':{'cuda':5}})
        put(run/'campaign.json',{'application':'fusion','config':{'runtime':'local','populations':2},'knobs':{'sim':{'device':'cuda'}}})
        for i in (0,1):
            pop=run/'populations'/f'p{i:03d}';session=f'asyncflow.session.x{i}'
            (pop/session).mkdir(parents=True);(pop/'rhapsody').mkdir()
            put(pop/'population.json',{'index':i,'node':f'n{i}'})
            path=pop/'rhapsody'/f'{session}.100.telemetry.jsonl'
            def row(kind,t=100,tid='a',trace='T',sid=session):
                return dict(event_type=kind,event_time=t,session_id=sid,task_id=tid,trace_id=trace,span_id=tid,
                   backend='concurrent',attributes={'executable':'evaluate_on_gpu'},node_id=None)
            events=[row('SessionStarted')]
            for tid,t in (('a',100.999),('b',101),('c',101.999),('d',102)):
                events += [row('TaskStarted',t-0.4,tid),row('TaskCompleted',t,tid)]
            events += [row('TaskCompleted',101,'b'),row('TaskCompleted',101,'orphan'),
                       row('TaskStarted',101,'bad'),row('TaskCompleted',101,'bad','wrong trace'),
                       row('TaskCompleted',101,'foreign',sid='other')]
            path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        n={'peak':{'epoch':101},'best_contiguous_mean':{'60':{'start_epoch':100}}}
        w={'start':100,'end':160,'endpoints':['http://n0:8100','http://n1:8100'],
           'metadata':{'run_path':str(attempt),'slurm_allocation_id':'8'}}
        data=survey(w,n,{101,102},cache,2)
        assert data['status']=='partial' and data['sessions_analyzed']==2
        assert data['matched_tasks_by_executable']=={'evaluate_on_gpu':8}
        assert data['issues']=={'duplicate_identical_events':2,'completions_without_start':2,'conflicting_completed_tasks':2,'foreign_session_events':2}
        assert data['positive_full_fleet_decode_seconds']['matched_task_completions']==6
        assert data['peak_second']['matched_task_completions']==4 and data['peak_second']['completions_by_attested_population_host']=={'n0':2,'n1':2}
        assert data['best_contiguous_60s']['matched_task_completions']==8 and data['best_contiguous_60s']['seconds_with_completed_task']==3
        assert data['peak_second']['completions_by_explicit_task_node_id']=={}
        assert survey(w,n,{101,102},cache,2)['peak_second']==data['peak_second']
        assert read_session(('s',[],cache,'evaluate_placed','dragon_native',0))['deferred']
        f=run/'run_record.json';j=json.loads(f.read_text());j['sim']='fixture';put(f,j)
        data=survey(w,n,{101,102},cache,2)
        assert data['status']=='unavailable' and data['peak_second'] is None
    print('Solver session/task/trace matches, native epoch edges, duplicate and orphan handling, physical host provenance, fixture rejection and cache replay passed.')


if __name__=='__main__':
    main()
