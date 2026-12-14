"""Validate fleet membership and freeze the order used for campaign offsets."""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit


def inventory(job: Path, selected=None):
    urls = (job / "fleet/endpoints").read_text().split()
    blocks = {}
    physical = set()
    for url in urls:
        endpoint = urlsplit(url)
        host = endpoint.hostname
        if (not host or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", host) or
                endpoint.scheme not in ("http", "https") or not endpoint.port or
                url != f"{endpoint.scheme}://{host}:{endpoint.port}"):
            raise ValueError("expected one base URL per GPU, in the form http://short-host:port")
        if (host, endpoint.port) in physical:
            raise ValueError(f"duplicate physical endpoint on {host}")
        physical.add((host, endpoint.port))
        blocks.setdefault(host, []).append(url)
    if urls != [url for block in blocks.values() for url in block]:
        raise ValueError("fleet endpoints must be grouped by host")
    hosts = list(blocks) if selected is None else selected
    if not hosts or len(set(hosts)) != len(hosts) or not set(hosts) <= blocks.keys():
        raise ValueError("select unique, nonempty hosts from the fleet inventory")
    nodes = {}
    for host in hosts:
        folder = job / "nodes" / host
        if (folder / "fleet/endpoints").read_text().split() != blocks[host]:
            raise ValueError(f"GPU inventory and fleet endpoint order differ on {host}")
        hw = json.loads((folder / "hardware.json").read_text())
        cpus = hw["cpus"]
        visible = [str(gpu) for gpu in hw["visible_devices"]]
        count = len(blocks[host])
        if (len(visible) != count or len(set(visible)) != count or count != len(blocks[hosts[0]]) or
                not all(gpu.isdigit() or gpu.startswith(("GPU-", "MIG-")) for gpu in visible)):
            raise ValueError(f"missing, duplicate or inconsistent GPU inventory on {host}")
        if (not all(type(cpu) is int and cpu >= 0 for cpu in cpus) or len(set(cpus)) != len(cpus)
                or len(cpus) < count * 3):
            raise ValueError(f"need three or more distinct CPUs per GPU on {host}")
        nodes[host] = dict(cpus=sorted(cpus), visible_devices=visible, endpoints=blocks[host])
    return nodes


def assignments(nodes, campaigns, first):
    """Use the serving node's GPU order. Reserve the first two CPUs per model server."""
    offset = first
    for host, info in nodes.items():
        urls, cpus = info["endpoints"], info["cpus"]
        count = len(urls)
        per = (len(cpus) - 2 * count) // count
        for index, (url, gpu) in enumerate(zip(urls, info["visible_devices"], strict=True)):
            start = 2 * count + index * per
            yield dict(host=host, index=index, endpoint=url, visible_gpu=gpu,
                       cpus=cpus[start:start+per], first_campaign=offset, campaign_count=campaigns)
            offset += campaigns
