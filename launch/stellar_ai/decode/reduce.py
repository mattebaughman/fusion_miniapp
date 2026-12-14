"""Measure overlapping executed one-token decode lanes on a shared time axis.

CUDA begin and end event completion probes give causal time bounds. For the
strict curve we use only the time after the begin is known complete and before
the end is known complete (last unsuccessful query, or before end recording).
Four-timestamp exchanges bound host-minus-controller time without assuming
path symmetry. Nearby bracketed samples are rolled forward/back at 1000 ppm
relative drift (500 ppm per host), with sample RTT allowance. A paired clock
inconsistency, failed GPU event, unsupported model parallelism, or speculative
execution excludes that observation. Separately aligned estimates use CUDA
duration to locate the forward within its host bounds. Values count post-prompt
one-token, sampling-eligible lanes in a real model forward's event envelope.
They measure decode batch concurrency, not simultaneous physical ALU activity.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import heapq
import itertools
import json
import math
from pathlib import Path
import time

NS = 1_000_000_000
MAX_CLOCK_AGE = 10 * NS

def lines(path):
    with path.open() as stream:
        for line in stream:
            try: yield json.loads(line)
            except ValueError: continue  # a writer can be appending its last line

class Clock:
    def __init__(self, path, boot):
        self.rows = []
        if path.exists():
            for r in lines(path):
                if r.get('boot_id','').replace('-','') != boot.replace('-',''):
                    continue
                if r['offset_lo_ns'] <= r['offset_hi_ns']:
                    self.rows.append(r)
        self.rows.sort(key=lambda r:r['host_epoch_ns'])
        self.ts = [r['host_epoch_ns'] for r in self.rows]

    def offset(self,t):
        idx=bisect_left(self.ts,t)
        usable=[]
        for i in range(max(0,idx-1),min(idx+1,len(self.rows))):
            r=self.rows[i]
            dt=abs(t-r['host_epoch_ns'])
            if dt>MAX_CLOCK_AGE:
                continue
            drift=(dt+r['rtt_ns'])//1000+2000
            usable.append((r['offset_lo_ns']-drift,r['offset_hi_ns']+drift))
        if usable:
            lo=max(v[0] for v in usable)
            hi=min(v[1] for v in usable)
            if lo<=hi:
                return lo,hi
        return None

def stream_rows(path, earliest):
    """Seek into ordered append-only traces by event-observation time."""
    with path.open('rb') as f:
        first=f.readline()
        if not first.endswith(b'\n'):
            return
        try: meta=json.loads(first)
        except ValueError: return
        yield meta
        head=f.tell()
        f.seek(0,2)
        end=f.tell()
        left,right=head,end
        while right-left>262144:
            middle=(left+right)//2
            f.seek(middle)
            f.readline()
            pos=f.tell()
            raw=f.readline()
            try: row=json.loads(raw)
            except ValueError:
                right=middle
                continue
            t=row.get('e1',row.get('utc_ns',0))
            if t<earliest:
                left=pos
            else:
                right=middle
        f.seek(left)
        for raw in f:
            if not raw.endswith(b'\n'):
                continue
            try: yield json.loads(raw)
            except ValueError: continue

def engine_changes(intervals):
    """Count at most one batch per GPU at any instant, also across restarts."""
    events=[]
    for i,(a,b,n) in enumerate(intervals):
        if a<b and n:
            events.append((a,i,n))
            events.append((b,i,0))
    active={}
    prev=0
    for t,group in itertools.groupby(sorted(events),lambda x:x[0]):
        for _,i,n in group:
            if n:
                active[i]=n
            else:
                active.pop(i,None)
        now=max(active.values(),default=0)
        if now!=prev:
            yield t,now-prev,int(now>0)-int(prev>0)
            prev=now

def sweep(engines, window, levels=(.5,.9,.95,.99)):
    start,end=window
    changes=heapq.merge(*(engine_changes(iv) for iv in engines.values()))
    histogram=Counter()
    live=count=peak=peak_engines=0
    prev=start
    peak_t=None
    seconds=[]
    for t,group in itertools.groupby(changes,lambda x:x[0]):
        if t>prev:
            histogram[live]+=t-prev
            seconds.append((prev,t,live,count))
            if live>peak:
                peak,peak_engines,peak_t=live,count,prev
        for _,d,e in group:
            live+=d
            count+=e
        prev=t
    if end>prev:
        histogram[live]+=end-prev
        seconds.append((prev,end,live,count))
        if live>peak:
            peak,peak_engines,peak_t=live,count,prev
    duration=end-start
    quantiles={}
    for q in levels:
        n=0
        for value,weight in sorted(histogram.items()):
            n+=weight
            if n>=q*duration:
                quantiles['p'+str(int(q*100))]=value
                break
    cutoff=math.ceil(.9*peak)
    total_above=sum(w for v,w in histogram.items() if v>=cutoff)/NS if peak else 0
    longest=streak=0
    if peak:
        for left,right,value,_ in seconds:
            streak=streak+right-left if value>=cutoff else 0
            longest=max(longest,streak)
    return dict(peak=peak,peak_contributing_engines=peak_engines,peak_epoch_ns=peak_t,
                longest_consecutive_s_ge_90pct_peak=longest/NS,
                s_ge_90pct_peak=total_above, percentiles=quantiles,
                mean_decode=sum(v*w for v,w in histogram.items())/duration,
                positive_s=(duration-histogram[0])/NS),seconds

def clip(store, key, a,b,n,window):
    a,b=max(a,window[0]),min(b,window[1])
    if b>a and n>0:
        store[key].append((a,b,n))

def estimate(row):
    a,b,c,d=row['s0'],row['s1'],row['e0'],row['e1']
    duration=round(row['gpu_ms']*1e6)
    lo=max(a,c-duration)
    hi=min(b,d-duration)
    if lo<=hi:
        start=(lo+hi)//2
        return start,start+duration
    return (a+b)//2,(c+d)//2

def make_summary(phase,job,series_path=None):
    plan=json.loads((phase/'plan.json').read_text())
    window=(round(plan['start_epoch_s']*NS),round((plan.get('end_epoch_s') or time.time())*NS))
    if window[1]<=window[0]:
        raise ValueError('Non-positive observation window')
    hosts=[h.split('.')[0] for h in plan['hosts']]
    gpus=plan.get("gpus_per_node",8)
    if not hosts or len(hosts)!=len(set(hosts)) or type(gpus) is not int or gpus<1:
        raise ValueError("Need unique physical hosts and positive GPU count")
    expected=len(hosts)*gpus
    stats=Counter()
    stores={k:defaultdict(list) for k in ('direct','ntp','aligned','outer')}
    per_engine={}
    node_clocks={}
    all_step_engines=set()
    strict_engines={'direct':set(),'ntp':set()}
    for host in hosts:
        for path in sorted((job/'nodes'/host/'decode').glob('batch-*.jsonl')):
            stream=stream_rows(path,window[0]-2*NS)
            meta=next(stream,None)
            if not meta or meta.get('event')!='open':
                stats['invalid_metadata']+=1
                continue
            if meta.get('spec') or meta.get('pp')!=1 or meta.get('tp')!=1 or meta.get('ubatching') or meta.get('host')!=host:
                stats['unsupported_engine']+=1
                continue
            gpu=int(meta['gpu'])
            if not 0<=gpu<gpus:
                stats['invalid_gpu']+=1
                continue
            key=(host,gpu)
            clock_key=host,meta['boot_id']
            if clock_key not in node_clocks:
                node_clocks[clock_key]=Clock(job/'clocks'/f'{host}.jsonl',meta['boot_id'])
            clock=node_clocks[clock_key]
            for row in stream:
                if row.get('event')!='step':
                    if window[0] <= row.get('utc_ns',0) <= window[1]:
                        stats['observer_errors']+=1
                    continue
                a,b,c,d=row['s0'],row['s1'],row['e0'],row['e1']
                if d<window[0]-NS:
                    continue
                if a>window[1]+NS:
                    break
                if (row.get('forward_error') or a>b or c>d or a>c or b>d or
                    not math.isfinite(row['gpu_ms']) or row['gpu_ms']<=0 or
                    abs(row.get('wall_monotonic_delta_ns',0))>5_000_000+(d-a)//1000):
                    stats['excluded_invalid_forward_or_clock']+=1
                    continue
                mid=(a+d)//2
                offset_begin=clock.offset(a)
                offset_end=clock.offset(d)
                direct=offset_begin is not None and offset_end is not None
                ntp=row.get('ntp_ns')
                if ntp is not None:
                    # Kernel maximum error at recent read, plus 500 ppm slew and syscall rounding.
                    ntp+=max(abs(a-row['ntp_t']),abs(d-row['ntp_t']))//2000+2000
                if direct:
                    # The earliest possible start and latest possible end for each forward.
                    outer_a,outer_b=a-offset_begin[1],d-offset_end[0]
                else:
                    outer_a,outer_b=a-(ntp or 0),d+(ntp or 0)
                if outer_b<window[0] or outer_a>window[1]:
                    continue
                # Keep only batches whose outer envelope lies inside the workload window.
                # This deliberately drops ambiguous first/last batches and isolates phases.
                if outer_a<window[0] or outer_b>window[1]:
                    stats['excluded_phase_boundary']+=1
                    continue
                n=int(row['c'][0])
                if not 0<=n<=row['c'][1] or sum(row['c'][1:3])<=0:
                    stats['invalid_counts']+=1
                    continue
                stats['completed_forwards']+=1
                stats['forwards_containing_decode']+=int(n>0)
                all_step_engines.add(key)
                eng=per_engine.setdefault(f'{host}/{gpu}',dict(forwards=0,strict_decode_lane_steps=0,
                        peak_decode_in_single_forward=0, gpu_forward_ms=0.,prefill_input_tokens=0,
                        post_prompt_input_tokens=0, direct_clock_forwards=0, strict_intervals=0))
                eng['forwards']+=1
                eng['strict_decode_lane_steps']+=n
                eng['peak_decode_in_single_forward']=max(eng['peak_decode_in_single_forward'],n)
                eng['gpu_forward_ms']+=row['gpu_ms']
                eng['prefill_input_tokens']+=row['c'][4]
                eng['post_prompt_input_tokens']+=row['c'][5]
                if direct:
                    # Clock offset can change during a long batch. Compute bounds at
                    # the two inner observation times directly, too.
                    at_b,at_c=clock.offset(b),clock.offset(c)
                    if at_b is not None and at_c is not None:
                        inner_a,inner_b=b-at_b[0],c-at_c[1]
                        clip(stores['direct'],key,inner_a,inner_b,n,window)
                        strict_engines['direct'].add(key)
                        eng['direct_clock_forwards']+=1
                        eng['strict_intervals']+=int(inner_a<inner_b and n>0)
                if ntp is not None:
                    clip(stores['ntp'],key,b+ntp,c-ntp,n,window)
                    strict_engines['ntp'].add(key)
                if direct or ntp is not None:
                    drop=(sum(offset_begin)//2,sum(offset_end)//2) if direct else (0,0)
                    s,e=estimate(row)
                    clip(stores['aligned'],key,s-drop[0],e-drop[1],n,window)
                    clip(stores['outer'],key,outer_a,outer_b,n,window)
    summaries={}
    curves={}
    for mode in stores:
        summaries[mode],curves[mode]=sweep(stores[mode],window)
    # Never combine intervals expressed in different frames to form a strict peak.
    # Prefer the directly referenced curve. Fall back to the all-UTC curve when no
    # directly calibrated forwards were available. Report both independently.
    method='direct' if strict_engines['direct'] else 'ntp'
    strict=summaries[method]
    result=dict(branch=plan.get('branch'),phase=phase.name,window_start_ns=window[0],
                window_end_ns=window[1],duration_s=(window[1]-window[0])/NS,
                engines_observed=len(all_step_engines),engines_expected=expected,
                full_fleet_seen=len(all_step_engines)==expected,missing_engines=[
                    f'{h}/{g}' for h in hosts for g in range(gpus) if (h,g) not in all_step_engines],
                clock_method=method,strict_clock_engines=len(strict_engines[method]),
                strict_peak_concurrent_decode=strict['peak'] if strict_engines[method] else None,
                aligned_peak_concurrent_decode=summaries['aligned']['peak'] if all_step_engines else None,
                peak_contributing_engines=strict['peak_contributing_engines'],
                strict_s_ge_90pct_peak=strict['s_ge_90pct_peak'],
                strict_time_weighted_percentiles=strict['percentiles'],counts=dict(stats),
                bounds=summaries,per_engine=per_engine)
    if series_path:
        # One row per UTC second; actual extrema come from the event sweep.
        with series_path.open('w',newline='') as out:
            writer=csv.writer(out)
            names=('strict','aligned','outer')
            writer.writerow(['start_controller_epoch_ns','end_controller_epoch_ns',
                             *(f'{k}_{v}' for k in names for v in ('mean','peak'))])
            series=[curves[k] for k in (method,'aligned','outer')]
            pointers=[0]*len(series)
            begin=window[0]
            while begin<window[1]:
                end=min((begin//NS+1)*NS,window[1])
                values=[]
                for i,curve in enumerate(series):
                    ptr=pointers[i]; integral=0; peak=0
                    while ptr<len(curve):
                        left,right,value,_=curve[ptr]
                        weight=min(right,end)-max(left,begin)
                        if weight>0:
                            integral+=weight*value
                            peak=max(peak,value)
                        if right>end:
                            break
                        ptr+=1
                    pointers[i]=ptr
                    values.extend((round(integral/(end-begin),4),peak))
                writer.writerow([begin,end,*values])
                begin=end
    return result

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',type=Path)
    arg.add_argument('job',type=Path)
    arg.add_argument('--out',type=Path)
    arg.add_argument('--series',type=Path)
    a=arg.parse_args()
    output=a.out or a.phase/'decode-summary.json'
    series=a.series or (None if a.out else a.phase/'decode-seconds.csv')
    result=make_summary(a.phase,a.job,series)
    tmp=output.with_name(output.name+'.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(output)
    print(json.dumps({k:result[k] for k in ('phase','strict_peak_concurrent_decode','aligned_peak_concurrent_decode','engines_observed','engines_expected','peak_contributing_engines')}))
if __name__=='__main__':
    main()
