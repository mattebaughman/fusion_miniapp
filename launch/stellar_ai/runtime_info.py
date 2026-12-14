"""Record package revisions and the Dragon transport used by this Python environment."""
import argparse
import ast
import hashlib
from importlib import metadata
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import re

# The two historical installations have the same wheel version. Check the
# Python module on disk, since the version string does not identify the fix.
REFERENCE_IO = "795b84ca03b882e045d40b8396d2cf9498279cf294621aaaa1cdc516e9751932"


def reviewed_copy(data):
    """Recognize the payload copy in the reviewed Dragon TCP writer."""
    tree = ast.parse(data)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PayloadBytesIO"]
    if len(classes) != 1 or not any(isinstance(b, ast.Name) and b.id == "StructIO" for b in classes[0].bases):
        return False
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == "write"]
    if len(methods) != 1 or methods[0].decorator_list or [arg.arg for arg in methods[0].args.args] != [
            "self", "writer", "payload"]:
        return False
    body = methods[0].body
    if ast.get_docstring(methods[0]) is not None:
        body = body[1:]
    reviewed = ast.parse("super().write(writer, len(payload))\nwriter.write(bytes(payload.data))").body
    return [ast.dump(stmt) for stmt in body] == [ast.dump(stmt) for stmt in reviewed]


def inventory():
    versions = {}
    for name in ("autonmi-py", "autonmi", "flowgentic", "rhapsody-py", "radical.asyncflow",
                 "wfminiapi", "dragonhpc", "torch", "vllm"):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        info = versions[name] = {"version": package.version}
        # Never copy the origin URL, environment or installation paths.
        try:
            direct = json.loads(package.read_text("direct_url.json") or "{}")
            revision = direct.get("vcs_info", {}).get("commit_id")
            if isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40,64}", revision):
                info["revision"] = revision
        except (ValueError, OSError, AttributeError):
            pass
    result = {"python": platform.python_version(), "distributions": versions, "dragon_tcp": None}
    spec = find_spec("dragon")
    if spec and spec.origin:
        try:
            data = (Path(spec.origin).parent / "transport/tcp/io.py").read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            result["dragon_tcp"] = {"sha256": digest, "reference_match": digest == REFERENCE_IO,
                                    "reviewed_copy": reviewed_copy(data)}
        except (OSError, SyntaxError, ValueError):
            result["dragon_tcp"] = {"unavailable": True}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-transport", action="store_true",
                        help="require the reference Dragon transport or its known copy operation")
    args = parser.parse_args()
    data = inventory()
    print(json.dumps(data, indent=2))
    tcp = data["dragon_tcp"] or {}
    if args.check_transport and not (tcp.get("reference_match") or tcp.get("reviewed_copy")):
        parser.exit(1, "Transport differs from the reviewed configuration. Check this build before comparing runs.\n")
