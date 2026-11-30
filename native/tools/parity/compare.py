"""Compare independent observations, keeping both the case key and the first disagreements."""

import json
import re
from dataclasses import dataclass, field


@dataclass
class Row:
    cases: int = 0
    differences: int = 0
    detail: str = ""
    examples: list = field(default_factory=list)

    def check(self, key, expected, actual):
        self.cases += 1
        if expected != actual:
            self.differences += 1
            if len(self.examples) < 8:
                self.examples.append({"case": key, "reference": expected, "native": actual})


def compare_doc_types(rows, expected, actual):
    left, right = expected["types"], actual["types"]
    row = rows["docs type text"]
    for port in sorted(left.keys() | right.keys()):
        reference, native = left.get(port), right.get(port)
        if reference != native or (reference and reference[0] == "type"):
            row.check(port, reference, native)
    options = sum(1 for value in left.values() if value[0] == "options")
    unlisted = sum(1 for value in left.values() if value[0] == "unlisted")
    row.detail = f"{len(left)} ports inspected, {options} options only, {unlisted} unlisted"
    left, right = expected["conditions"], actual["conditions"]
    for port in sorted(left.keys() | right.keys()):
        rows["docs condition text"].check(port, left.get(port), right.get(port))


def indexed(entries, key):
    result = {key(entry): entry for entry in entries}
    if len(result) != len(entries):
        raise ValueError("Duplicate case identifiers in a dump")
    return result


def paired(left, right, where):
    if left.keys() != right.keys():
        missing = list(left.keys() - right.keys())[:8]
        extra = list(right.keys() - left.keys())[:8]
        raise ValueError(f"{where} has different keys (missing {missing}, extra {extra})")
    for key, value in left.items():
        yield key, value, right[key]


def compare_doc_search(rows, query, expected, actual):
    def order(groups):
        return [(category, [name for name, _ in entries]) for category, entries in groups]

    rows["docs search order"].check(query, order(expected), order(actual))
    ref = {name: score for _, entries in expected for name, score in entries}
    scores = {name: score for _, entries in actual for name, score in entries}
    errors = {name: [ref.get(name), scores.get(name)] for name in ref.keys() | scores.keys()
              if name not in ref or name not in scores or abs(scores[name] - ref[name]) > 1e-9}
    rows["docs search scores"].check(query, {}, errors)


def compare_catalog(rows, expected, actual, singles):
    outputs = {}
    rules = set()
    controls = {"single": Row(), "double": Row()}
    connected_rows = Row()
    defaults = Row()
    validity = Row()
    unique = Row()

    def state(schema, where, ref, native, visibility):
        keys = [k for k in ("visible", "buttons", "unavailable") if k in ref]
        visibility.check(where, [ref[k] for k in keys], [native[k] for k in keys])
        validity.check(where, ref["validity"], native["validity"])
        for port, tags, other in paired(dict(ref["outputs"]), dict(native["outputs"]), where):
            socket = (schema, port)
            outputs.setdefault(socket, None)
            tags, other = tags or [], other or []
            rows["output label observations"].check((where, port), tags, other)
            if tags != other:
                if outputs[socket] is None:
                    outputs[socket] = (where, tags, other)
                changed = set(tags) ^ set(other)
                if any(re.fullmatch(r"\d+x\d+", v) for v in changed):
                    rule = "size"
                elif changed.intersection(("Gray", "RGB", "RGBA")):
                    rule = "channels"
                elif any(v.startswith("[") and v.endswith("]") for v in changed):
                    rule = "sequence"
                elif any(re.match(r"^(int )?[-0-9.]+(\.\.[-0-9.]+)?$|^int [≥≤] |^-?[0-9]", v)
                         for v in set(tags) - set(other)):
                    rule = "number"
                else:
                    rule = "text or model"
                rules.add((socket, rule))

    for schema, ref, native in paired(expected["nodes"], actual["nodes"], "schemas"):
        state(schema, schema, ref["base"], native["base"], defaults)
        for prop, level, key in (
            ("variants", "single", lambda e: (e["input"], json.dumps(e["value"], sort_keys=True))),
            ("pairs", "double", lambda e: e["key"]),
        ):
            a, b = (indexed(n[prop], key) for n in (ref, native))
            for name, value, other in paired(a, b, schema):
                state(schema, f"{schema} {name}", value, other, controls[level])

    for source, refs, others in paired(expected["connections"], actual["connections"], "sources"):
        group = "single" if source in singles else "sequence"
        for port, ref, native in paired(refs, others, source):
            key = f"{source} -> {port}"
            rows[f"{group} connections"].check(key, ref["accepted"], native["accepted"])
            if not ref["accepted"]:
                rows[f"{group} refusal text"].check(key, ref["reason"], native.get("reason"))
            elif native["accepted"]:
                state(port.rsplit("#", 1)[0], key, ref, native, connected_rows)

    for name, refs, others in paired(expected["pairs"], actual["pairs"], "source pairs"):
        for port, ref, native in paired(refs, others, name):
            key = f"{name} -> {port}"
            rows["source pairs"].check(key, ref["accepted"], native["accepted"])
            if not ref["accepted"]:
                rows["pair refusal text"].check(key, ref["reason"], native.get("reason"))
            elif native["accepted"]:
                validity.check(key, ref["validity"], native["validity"])

    for (node, port), first in outputs.items():
        if first is None:
            unique.cases += 1
        else:
            key, left, right = first
            unique.check(f"{node}#{port} in {key}", left, right)
    unique.detail = f"{len(expected['nodes'])} schemas, {len(rules)} output/rule differences"
    rows["output labels"] = unique
    rows["default rows and options"] = defaults
    rows["single control rows and options"] = controls["single"]
    rows["double control rows and options"] = controls["double"]
    rows["connected visible rows"] = connected_rows
    rows["node validity and message"] = validity


def compare_chains(rows, chains, expected, actual):
    for i, (chain, ref, native) in enumerate(zip(chains, expected, actual, strict=True)):
        rows["chain links"].check(i, [], native["links"])
        if len(ref["validity"]) != len(chain["nodes"]):
            raise ValueError(f"Missing reference validities for chain {i}")
        for j, (left, right) in enumerate(zip(ref["validity"], native["validity"], strict=True)):
            rows["chain validity"].check([i, j], left, right)
        offers = rows["chain offers"]
        for key, left, right in paired(ref["offers"], native["offers"], f"chain {i}"):
            offers.check((i, key), left, right)
    rows["chain links"].detail = f"{len(chains)} graphs"


def compare_arithmetic(rows, reference, actual):
    for case, native in zip(reference, actual, strict=True):
        inputs = case["inputs"]
        left = case["expected"]
        right = native.get("number")
        libm = inputs["1"] == "log" or (inputs["1"] == "pow" and not float(inputs["2"]).is_integer())
        permitted = (libm and isinstance(left, (float, int)) and isinstance(right, (float, int))
                     and abs(right - left) <= 1e-14 * abs(left))
        if left != right and permitted:
            rows["allowed log and fractional power"].check(inputs, left, right)
            rows["arithmetic"].cases += 1
        else:
            rows["arithmetic"].check(inputs, left, right)
