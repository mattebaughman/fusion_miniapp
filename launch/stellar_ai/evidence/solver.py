"""Join RHAPSODY solver lifecycle receipts to aligned native decode seconds via immutable population logs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit


SESSION = re.compile(r'^(asyncflow\.session\.[^.]+)\.\d+\.telemetry\.jsonl$')
MODES={'local':('evaluate_on_gpu','concurrent'),'dragon':('evaluate_placed','dragon_native')}
SESSION_SCHEMA=3
PHASE_SCHEMA=4


def obj(path):
    if not path.is_file():
        return {}
    try:
        data=json.loads(path.read_bytes())
        return data if isinstance(data,dict) else {}
    except (ValueError,OSError):
        return {}


def host(name):
    return str(name).lower().split('.')[0] if name else None


def snapshot(path):
    st=path.stat()
    return (str(path),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def cached(path,key):
    try:
        with path.open('rb') as stream:
            envelope=json.load(stream)
        data=envelope['payload']
        if envelope['input_sha256']==key and envelope['payload_sha256']==identity(data):
            return data
    except (FileNotFoundError,ValueError,KeyError,TypeError,UnicodeDecodeError):
        pass
    return None


def commit(path,key,result):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    envelope={'input_sha256':key,'payload_sha256':identity(result),'payload':result}
    with tmp.open('w') as stream:
        json.dump(envelope,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')
    tmp.replace(path)


def read_session(job):
    try:
        return read_original_session(job)
    except OSError as error:
        return {'session':job[0],'error':str(error),'retryable':True}
    except (ValueError,TypeError,KeyError,AttributeError) as error:
        return {'session':job[0],'error':str(error)}


def read_original_session(job):
    session, files, folder, exe, backend, until = job
    if time.time() >= until:
        return {'deferred':True,'session':session}
    began=time.process_time()
    metadata=[snapshot(p) for p in files]
    key=identity([SESSION_SCHEMA,session,metadata,exe,backend])
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/(key+'.json')
    previous=cached(cache,key)
    if previous is not None:
        return {**previous,'work':{'session_receipt_hits':1,'raw_bytes_read':0,'worker_cpu_s':time.process_time()-began}}
    total_lines=0
    bytes_finished=0
    starts,ends={},{}
    failed=set()
    conflicts=set()
    issues=Counter()
    resources=set()
    session_starts=0
    session_ends=0
    for path in files:
        with path.open('rb') as stream:
            number=0
            for number,line in enumerate(stream,1):
                if number % 8192 == 0 and time.time() >= until:
                    return {'deferred':True,'session':session,'work':{'raw_bytes_read':bytes_finished+stream.tell(),
                           'worker_cpu_s':time.process_time()-began}}
                # Other workflow events can be tens of gigabytes, including queued model requests.
                if not any(token in line for token in (b'"TaskCompleted"',b'"TaskStarted"',b'"TaskFailed"',b'"TaskCancelled"',b'"ResourceUpdate"',b'"SessionStarted"',b'"SessionEnded"')):
                    continue
                try:
                    row=json.loads(line)
                except ValueError:
                    issues['malformed_candidate_events']+=1
                    continue
                if row.get('session_id')!=session:
                    issues['foreign_session_events']+=1
                    continue
                kind=row.get('event_type')
                if kind=='SessionStarted':
                    session_starts+=1
                    continue
                if kind=='SessionEnded':
                    session_ends+=1
                    continue
                if kind=='ResourceUpdate':
                    if row.get('node_id'):
                        resources.add(host(row['node_id']))
                    continue
                if (row.get('attributes') or {}).get('executable')!=exe:
                    continue
                tid=row.get('task_id')
                t=row.get('event_time')
                trace=(row.get('trace_id'),row.get('span_id'))
                if not isinstance(tid,str) or not tid or type(t) not in (int,float) or not math.isfinite(t) or row.get('backend')!=backend or not all(trace):
                    issues['invalid_solver_events']+=1
                    continue
                if kind in ('TaskFailed','TaskCancelled'):
                    failed.add(tid)
                    continue
                if kind not in ('TaskStarted','TaskCompleted'):
                    continue
                target=starts if kind=='TaskStarted' else ends
                observation=(t,trace,host(row.get('node_id')))
                if tid in target:
                    if target[tid]!=observation:
                        conflicts.add(tid)
                    else:
                        issues['duplicate_identical_events']+=1
                else:
                    target[tid]=observation
            total_lines+=number
            bytes_finished+=stream.tell()
    if metadata != [snapshot(p) for p in files]:
        return {'deferred':True,'session':session,'work':{'raw_bytes_read':bytes_finished,'worker_cpu_s':time.process_time()-began}}
    bins,active=Counter(),Counter()
    task_hosts=defaultdict(Counter)
    for tid,(end,trace,worker) in ends.items():
        if tid not in starts:
            issues['completions_without_start']+=1
            continue
        start,start_trace,start_host=starts[tid]
        if tid in failed or tid in conflicts or start>end or start_trace!=trace or (worker and start_host and worker!=start_host):
            issues['conflicting_completed_tasks']+=1
            continue
        second=math.floor(end)
        bins[second]+=1
        if worker:
            task_hosts[worker][second]+=1
        if start<end:
            active[math.floor(start)]+=1
            active[math.ceil(end)]-=1
    result={'telemetry_rows':total_lines,'source_bytes':bytes_finished,'session':session,'session_start_events':session_starts,'session_end_events':session_ends,'task_completions_seen':len(ends),
            'matched':sum(bins.values()),'unclosed_starts':len(set(starts)-set(ends)-failed),'task_failures_or_cancellations_seen':len(failed),
            'issues':dict(issues),'resource_hosts':sorted(resources),'bins':list(sorted(bins.items())),
            'active_diff':list(sorted(active.items())),'explicit_task_hosts':{h:list(v.items()) for h,v in task_hosts.items()}}
    commit(cache,key,result)
    return {**result,'work':{'sessions_parsed':1,'raw_bytes_read':bytes_finished,'worker_cpu_s':time.process_time()-began}}


def source_runs(attempt, meta):
    audit=meta.get('original_shard_audit')
    if audit:
        for shard in audit.get('shards',[]):
            h=shard['host']
            folder=attempt/'out'/h
            if not meta.get('pernode_plan'):
                folder/=f"shard-{shard['slot']}"
            yield folder/'run',h
    else:
        yield attempt/'out',None


def survey(window,native,positive,output,workers):
    began=time.monotonic()
    meta=window['metadata']
    attempt=Path(meta['run_path'])
    hosts={host(urlsplit(u).hostname) for u in window['endpoints']}
    routes=meta.get('routing_evidence') or {}
    pernode=routes.get('node_reports') or {}
    notes=[]
    sources=[]
    assignments={}
    owner={}
    invalid=set()
    expected_pops=0
    scanned_pops=0
    allocation=meta.get('slurm_allocation_id')
    until=float(os.environ.get('FUSION_EVIDENCE_REDUCE_UNTIL',time.time()+3600))-10
    device_total=0
    control_inputs=[]
    for root,planned_host in source_runs(attempt,meta):
        campaign=obj(root/'campaign.json')
        final=root/'run_record.json'
        checkpoint=root/'run_record.partial.json'
        if not final.is_file() and checkpoint.is_file():
            notes.append(f'{root}: incomplete application checkpoint, missing final AUTONMI verdict')
            sources.append({'run':str(root), 'record_status':'incomplete', 'record_kind':'partial'})
            control_inputs.append(snapshot(checkpoint))
            continue
        record=obj(final)
        control_inputs.extend(snapshot(p) for p in (root/'campaign.json',final) if p.is_file())
        config=campaign.get('config') or {}
        mode=config.get('runtime')
        cpus=config.get('populations')
        raw=record.get('run') or {}
        source={'run':str(root),'application':campaign.get('application'),'configured_runtime':mode,'record_status':record.get('status'),
                'record_sim':record.get('sim'),'record_sim_device':((record.get('knobs') or {}).get('sim') or {}).get('device'),
                'campaign_sim_device':((campaign.get('knobs') or {}).get('sim') or {}).get('device'),
                'native_successful_cuda_evaluations':(record.get('devices') or {}).get('cuda'),
                'reported_allocation':raw.get('slurm_job_id'),'native_miniapp_git':raw.get('miniapp_git'),
                'native_execution_backends':raw.get('backends'),'expected_populations':cpus}
        sources.append(source)
        if type(cpus) is int and cpus>0:
            expected_pops+=cpus
        else:
            notes.append(f'{root}: no configured population count')
            continue
        if (mode not in MODES or source['application']!='fusion' or source['record_sim']!='real' or
            source['record_sim_device']!='cuda' or source['campaign_sim_device']!='cuda' or
            (allocation and str(raw.get('slurm_job_id'))!=str(allocation))):
            notes.append(f'{root}: no matching original real/CUDA campaign, runtime and allocation')
            continue
        exe,backend=MODES[mode]
        if type(source['native_successful_cuda_evaluations']) is int:
            device_total+=source['native_successful_cuda_evaluations']
        routing=pernode.get(planned_host,{}) if pernode else routes
        route=obj(Path(routing['path'])).get('populations',{}) if routing.get('path') else {}
        for index in range(cpus):
            name=f'p{index:03d}'
            pop=root/'populations'/name
            evidence={}
            pr=obj(pop/'population.json')
            if pr.get('index')==index and pr.get('node'):
                evidence['population_report']=host(pr['node'])
            route_host=route.get(name,{}).get('physical_host')
            if route_host:
                evidence['otel_or_population_route_audit']=host(route_host)
            if planned_host and host(raw.get('host'))==host(planned_host):
                evidence['node_scoped_native_run']=host(planned_host)
            files=defaultdict(list)
            for f in sorted((pop/'rhapsody').glob('*.telemetry.jsonl')):
                m=SESSION.fullmatch(f.name)
                if m and (pop/m[1]).is_dir():
                    files[m[1]].append(f)
                else:
                    notes.append(f'{f}: missing matching population session path')
            if files:
                scanned_pops+=1
            else:
                notes.append(f'{pop}: no attributable RHAPSODY event stream')
            for session,paths in files.items():
                if session in owner and owner[session]!=str(pop):
                    invalid.add(session)
                    notes.append(f'{session}: session identifier shared across population directories')
                owner[session]=str(pop)
                assignments[session]=(paths,exe,backend,evidence)
    jobs=[(sid,params[0],output/'solver-cache',params[1],params[2],until) for sid,params in assignments.items() if sid not in invalid]
    inventory={sid:[snapshot(p) for p in a[0]] for sid,a in sorted(assignments.items())}
    source_bytes=sum(file[3] for streams in inventory.values() for file in streams)
    phase_key=identity({'session_schema':SESSION_SCHEMA,'phase_schema':PHASE_SCHEMA,'epoch':[window['start'],window['end']],'hosts':sorted(hosts),
            'native_peak':(native.get('peak') or {}).get('epoch'),'best60':(native.get('best_contiguous_mean',{}).get('60') or {}).get('start_epoch'),
            'positive':sorted(positive),'controls':control_inputs,'sources':sources,'streams':inventory,
            'populations':owner,'assignment':{sid:a[1:] for sid,a in assignments.items()},'notes':notes,'invalid':sorted(invalid)})
    phase_file=output/'solver-phases'/(phase_key+'.json')
    previous=cached(phase_file,phase_key)
    if previous is not None:
        return {**previous,'receipt_identity':{'input_sha256':phase_key,'payload_sha256':identity(previous)},
                'reduction_work':{'phase_receipt_hit':True,'phase_receipt':str(phase_file),
                'raw_bytes_read':0,'worker_cpu_s':0.0,'elapsed_s':time.monotonic()-began}}
    work=Counter()
    event_rows=0
    backends=Counter()
    session_evidence=[]
    receipts,active=Counter(),Counter()
    byhost=defaultdict(Counter)
    explicit_workers=defaultdict(Counter)
    defects=Counter()
    deferred=False
    # One population stream per worker. Each completed stream is cached independently for recovery.
    if not jobs:
        notes.append('No eligible original solver telemetry sessions')
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs),4)) as pool:
            for data in pool.map(read_session,jobs,chunksize=1):
                sid=data['session']
                work.update(data.get('work',{}))
                event_rows+=data.get('telemetry_rows',0)
                if data.get('error'):
                    notes.append(f"{sid}: {data['error']}")
                    deferred = deferred or data.get('retryable',False)
                    continue
                if data.get('deferred'):
                    deferred=True
                    continue
                paths,exe,backend,signals=assignments[sid]
                signals=dict(signals)
                resource=data['resource_hosts']
                if len(resource)==1:
                    signals['session_resource_update']=resource[0]
                valid_hosts=set(signals.values())
                physical=next(iter(valid_hosts)) if len(valid_hosts)==1 and valid_hosts<=hosts else None
                if len(resource)>1 or (resource and physical and physical not in resource):
                    physical=None
                if not physical:
                    defects['sessions_without_unique_physical_host']+=1
                if data['session_start_events']!=1:
                    defects['sessions_without_unique_start_marker']+=1
                    continue
                defects.update(data['issues'])
                timeline=dict(data['bins'])
                receipts.update(timeline)
                active.update(dict(data['active_diff']))
                if physical:
                    byhost[physical].update(timeline)
                for h,raw_bins in data['explicit_task_hosts'].items():
                    if h in hosts:
                        explicit_workers[h].update(dict(raw_bins))
                    else:
                        defects['out_of_fleet_explicit_worker_events']+=sum(n for _,n in raw_bins)
                backends[exe]+=data['matched']
                session_evidence.append(dict(session=sid,population_path=owner[sid],physical_population_host=physical,
                    host_sources=signals,session_resource_hosts=resource,executable=exe,backend=backend,session_end_events=data['session_end_events'],
                    streams=[str(path) for path in paths],matched=data['matched'],unclosed_starts=data['unclosed_starts'],
                    task_failures_or_cancellations_seen=data['task_failures_or_cancellations_seen'],issues=data['issues']))
    lo,hi=math.ceil(window['start']),math.floor(window['end'])
    in_flight=set()
    level=sum(v for s,v in active.items() if s<lo)
    for second in range(lo,hi):
        level+=active[second]
        if level>0:
            in_flight.add(second)
    def section(seconds):
        if seconds is None or not session_evidence:
            return None
        epochs=set(seconds)
        totals={h:sum(hist[s] for s in epochs) for h,hist in byhost.items()}
        worker_counts={h:sum(hist[s] for s in epochs) for h,hist in explicit_workers.items()}
        return {'seconds':len(epochs),'matched_task_completions':sum(receipts[s] for s in epochs),
                'seconds_with_completed_task':sum(receipts[s]>0 for s in epochs),'seconds_with_matched_task_lifecycle_in_flight':len(epochs&in_flight),
                'completions_by_attested_population_host':{h:n for h,n in sorted(totals.items()) if n},
                'seconds_with_completion_by_attested_population_host':{h:sum(byhost[h][t]>0 for t in epochs) for h in sorted(hosts)},
                'seconds_with_completed_task_on_every_expected_population_host':sum(all(byhost[h][t]>0 for h in hosts) for t in epochs),
                'completions_by_explicit_task_node_id':{h:n for h,n in sorted(worker_counts.items()) if n}}
    peak=(native.get('peak') or {}).get('epoch')
    best=(native.get('best_contiguous_mean',{}).get('60') or {}).get('start_epoch')
    result=dict(source_bytes=source_bytes,telemetry_rows_in_analyzed_sessions=event_rows,
                status=('deferred' if deferred else 'unavailable' if not session_evidence else 'partial' if notes or defects or scanned_pops!=expected_pops else 'all expected populations observed'),
                expected_populations=expected_pops,populations_with_telemetry=scanned_pops,
                populations_analyzed=len({r['population_path'] for r in session_evidence}),sessions_analyzed=len(session_evidence),
                sessions_with_end_marker=sum(r['session_end_events']==1 for r in session_evidence),
                matched_tasks_by_executable=dict(backends),issues=dict(defects),notes=notes,sources=sources,sessions=session_evidence,
                full_phase_whole_seconds=section(range(lo,hi)),positive_full_fleet_decode_seconds=section(positive),
                peak_epoch=peak,peak_second=section([peak] if peak is not None else None),
                best_60s_start_epoch=best,best_contiguous_60s=section(range(best,best+60) if best is not None else None),
                native_device_counts_from_returned_campaigns=device_total if any(s.get('native_successful_cuda_evaluations') is not None for s in sources) else None,
                reason='CPU deadline while reading remaining telemetry' if deferred else None)
    if result['status']=='all expected populations observed':
        commit(phase_file,phase_key,result)
    return {**result,'receipt_identity':{'input_sha256':phase_key,'payload_sha256':identity(result)},
            'reduction_work':{**work,'phase_receipt_hit':False,'phase_receipt':str(phase_file) if phase_file.exists() else None,
                                       'elapsed_s':time.monotonic()-began}}
