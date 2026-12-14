#!/usr/bin/env python3
"""Map hosted agents to physical endpoints and check sampled model calls using per-population OTel."""
import argparse
from collections import Counter, defaultdict
import ipaddress
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
import zlib


def hostname(value):
    host = str(value).lower().rstrip('.')
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host.split('.')[0]


def endpoint(host, port, source):
    host = hostname(host)
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == 'localhost'
    return (source if loopback else host, int(port))


def records(path, counters):
    if not path.exists():
        return
    with path.open('rb') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError:
                counters['unreadable_jsonl_lines'] += 1


def process(out, physical=None):
    cfg = json.loads((out / 'campaign.json').read_text())
    config, knobs = cfg['config'], cfg['knobs']
    n, first, p = knobs['agents']['count'], knobs['agents']['first'], config['populations']
    if n % p:
        raise ValueError('The miniapp requires whole campaigns in each equal-size population')
    names = ['coordinator', 'generator', 'evaluator'] + [f'monitor{i}' for i in range(knobs['campaign']['slots'])]
    model = config['population'].get('model') or {}
    targets = [urlsplit(x) for x in model.get('endpoints', [])]
    ports = [(u.hostname, u.port or (443 if u.scheme == 'https' else 80)) for u in targets]
    if len(ports) != len(set(ports)):
        raise ValueError('Duplicate logical endpoints in recorded model configuration')
    seen_sources, observed = defaultdict(set), defaultdict(set)
    response_agents, response_ports = set(), set()
    observed_all, predicted = set(), Counter()
    examples, populations = [], {}
    counts = Counter()
    expected_physical = set(physical or ())
    placement = {}
    mismatch = Counter()

    def bad(reason, detail):
        mismatch[reason] += 1
        if len(examples) < 12:
            examples.append({'reason': reason, **detail})

    def resource_host(resource, pop):
        attrs = resource.get('attributes') or {}
        instance = str(attrs.get('service.instance.id') or '')
        if (attrs.get('autonmi.population') == pop and attrs.get('service.name') == 'autonmi'
                and '/' in instance):
            return hostname(instance.split('/')[0])
        return None

    for idx in range(p):
        label = f'p{idx:03d}'
        signals = defaultdict(set)
        pop = out / 'populations' / label / 'population.json'
        if pop.exists():
            report = json.loads(pop.read_text())
            if report.get('index') != idx:
                bad('population_index', {'directory': label, 'report_index': report.get('index')})
            if report.get('node'):
                signals['population_json'].add(hostname(report['node']))
            if report.get('agents') != n // p * len(names):
                bad('population_agent_count', {'population': label, 'reported': report.get('agents')})
        otel = out / 'otel' / label
        # A partial run may have only metrics, or only sampled spans. The first
        # qualifying metric export is enough for independent physical attribution.
        for metric in records(otel / 'metrics.jsonl', counts):
            for resource in metric.get('resource_metrics', ()):
                h = resource_host(resource.get('resource', {}), label)
                if h:
                    signals['otel_metrics'].add(h)
            if signals['otel_metrics']:
                break
        for span in records(otel / 'spans.jsonl', counts):
            src = resource_host(span.get('resource', {}), label)
            if src:
                signals['otel_spans'].add(src)
            attr = span.get('attributes') or {}
            if attr.get('gen_ai.operation.name') != 'chat':
                continue
            counts['chat_spans'] += 1
            agent = attr.get('gen_ai.conversation.id')
            peer = attr.get('server.address')
            port = attr.get('server.port')
            if not src or not isinstance(agent, str) or not peer or port is None:
                counts['chat_spans_unattributable'] += 1
                continue
            destination = endpoint(peer, port, src)
            counts['chat_spans_attributed'] += 1
            if src == destination[0]:
                counts['chat_spans_physically_local'] += 1
            else:
                counts['chat_spans_cross_node'] += 1
            if attr.get('gen_ai.response.id') and (span.get('status') or {}).get('status_code') != 'ERROR':
                counts['chat_spans_with_response_id'] += 1
                if src == destination[0]:
                    counts['response_spans_physically_local'] += 1
                else:
                    counts['response_spans_cross_node'] += 1
                response_agents.add(agent)
                response_ports.add(destination)
            if (span.get('status') or {}).get('status_code') == 'ERROR':
                counts['chat_spans_with_error_status'] += 1
            observed[destination].add(agent)
            observed_all.add(agent)
            seen_sources[agent].add(src)
            match = re.fullmatch(r'a(\d+)/([^/]+)', agent)
            if not match or match[2] not in names or not 0 <= int(match[1])-first < n:
                bad('unknown_agent', {'agent': agent, 'population': label})
                continue
            if (int(match[1]) - first) // (n // p) != idx:
                bad('agent_population', {'agent': agent, 'population': label})
            if ports:
                replica = zlib.crc32(agent.encode()) % len(ports)
                target = endpoint(*ports[replica], src)
                if target != destination or attr.get('flowgentic.fleet.replica', replica) != replica:
                    bad('observed_route', {'agent': agent, 'expected': target, 'sampled': destination})
        hosts = set().union(*signals.values()) if signals else set()
        if len(hosts) > 1:
            bad('conflicting_host_evidence', {'population': label, 'hosts': sorted(hosts)})
        h = next(iter(hosts)) if len(hosts) == 1 else None
        if h:
            placement[idx] = h
            for i in range(first + idx*(n//p), first + (idx+1)*(n//p)):
                for name in names:
                    if ports:
                        key = f'a{i}/{name}'
                        dest = endpoint(*ports[zlib.crc32(key.encode()) % len(ports)], h)
                        predicted[dest] += 1
        populations[label] = {'physical_host': h, 'sources': {key: sorted(v) for key,v in signals.items() if v}}
    for agent, hosts in seen_sources.items():
        if len(hosts) > 1:
            bad('multiple_client_hosts', {'agent': agent, 'hosts': sorted(hosts)})
    if expected_physical:
        for dest in sorted(set(predicted) | set(observed)):
            if dest not in expected_physical:
                bad('unserved_physical_endpoint', {'endpoint': dest})
    physical_keys = sorted(expected_physical | set(predicted) | set(observed))
    blocks = []
    for i in range(p):
        host = placement.get(i)
        if blocks and blocks[-1]['host'] == host:
            blocks[-1]['last_population'] = i
        else:
            blocks.append({'first_population': i, 'last_population': i, 'host': host})
    totals = {key: int(counts[key]) for key in ('chat_spans', 'chat_spans_attributed',
              'chat_spans_unattributable', 'chat_spans_physically_local', 'chat_spans_cross_node',
              'chat_spans_with_response_id','response_spans_physically_local','response_spans_cross_node',
              'chat_spans_with_error_status','unreadable_jsonl_lines')}
    return {
        'run_dir': str(out), 'mode': knobs['llm']['mode'], 'populations_configured': p,
        'populations_physically_attributed': len(placement), 'placement_complete': len(placement) == p,
        'population_blocks': blocks, 'populations': populations, 'hosted_agents_configured': n*len(names),
        'population_span_ratio_configured': config.get('telemetry', {}).get('span_ratio'),
        'pins_reconstructed': sum(predicted.values()), 'unique_agents_observed_making_model_calls': len(observed_all),
        'physical_endpoints_with_observed_calls': len(observed),
        'unique_agents_with_sampled_response_id': len(response_agents), 'physical_endpoints_with_response_id':len(response_ports),
        'route_evidence': ('contradicted' if mismatch else 'no_observed_chat_routes' if not counts['chat_spans_attributed']
                           else 'partial_placement' if len(placement) < p else 'consistent_sample'),
        'model_endpoint_order': [target.geturl() for target in targets], 'sample_counts': totals,
        'consistency_errors': dict(mismatch), 'error_examples': examples,
        'physical_endpoints': [{'host': h, 'port': port, 'configured_pins_from_actual_placement': predicted[(h,port)],
                               'unique_agents_seen_in_sampled_calls': len(observed[(h,port)])} for h,port in physical_keys],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='native output directory containing campaign.json and otel/')
    parser.add_argument('--physical-endpoints', type=Path, help='optional immutable phase-time physical URL manifest')
    parser.add_argument('--output', type=Path, help='JSON output (stdout by default)')
    args = parser.parse_args()
    physical = None
    if args.physical_endpoints:
        urls = map(urlsplit, args.physical_endpoints.read_text().split())
        physical = {(hostname(u.hostname), u.port or (443 if u.scheme == 'https' else 80)) for u in urls}
    result = process(args.out, physical)
    content = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(content)
    else:
        print(content, end='')
    raise SystemExit(1 if result['consistency_errors'] else 0)
