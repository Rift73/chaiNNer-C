"""Graph inputs for the cross-input validity rules and timing corpus."""

import json
from pathlib import Path
from typing import Any
from uuid import UUID


def node(schema, inputs=None) -> dict[str, Any]:
    return {"schemaId": f"chainner:{schema}", "inputs": inputs or {}}


def image(width, height, channels=1):
    source = node("image:load", {"0": "fixture.png"})
    source["types"] = {"0": {"type": "named", "name": "Image", "fields": {
        "width": width, "height": height, "channels": channels,
    }}}
    return source


def wired(*nodes) -> dict[str, Any]:
    last = len(nodes) - 1
    edges = [{"from": i, "output": 0, "to": last, "input": i} for i in range(last)]
    return {"nodes": list(nodes), "edges": edges}


def validity_cases():
    planes = "image:planes_to_rgb"
    return [
        wired(image(32, 24), image(16, 12), image(16, 12), node(planes)),
        wired(image(32, 24), image(15, 12), image(16, 12), node(planes)),
        wired(image(32, 24), image(15, 12), image(15, 12), node(planes)),
        wired(image(32, 24), image(16, 12), image(16, 12), node(planes, {"4": "bt2020c"})),
        wired(image(32, 24), image(16, 12), image(16, 12), node(planes, {"4": "ictcp"})),
        wired(image(32, 24), node("image:descale", {"1": 64, "2": 24})),
        wired(image(32, 24), node("image:descale", {"1": 16, "2": 12})),
        wired(node("utility:random_number", {"0": 101, "1": 200}), node("utility:percent")),
        wired(node("utility:percent", {"0": 101})),
    ]


def regex_cases():
    return [
        wired(node("utility:regex_replace", {"0": "a12b34", "1": "[0-9]+", "2": "X", "3": 1})),
        wired(node("utility:regex_find", {"0": "a12b34", "1": "[0-9]+"})),
    ]


def editor_graph_cases() -> list[dict[str, Any]]:
    percent = node("utility:percent", {"0": 20})
    text = node("utility:text", {"0": "20"})
    reverse = {"from": 1, "output": 0, "to": 0, "input": 0}
    cases: list[dict[str, Any]] = [
        {
            "name": "cycle before type mismatch",
            **wired(percent, text),
            "proposed": reverse,
        },
        {
            "name": "acyclic type refusal control",
            "nodes": [percent, text],
            "edges": [],
            "proposed": reverse,
        },
        {
            "name": "restored Denoise Color strength",
            **wired(image(32, 24, channels=2), node("image:fast_nlmeans")),
            "visibleInput": {"node": 1, "input": 2},
        },
    ]
    for name, source, divisor in [
        ("Run input error before division", node("utility:text", {"0": "abc"}), 0),
        ("valid Math Run control", node("utility:number", {"0": 6}), 2),
    ]:
        nodes = [source, node("utility:math", {"1": "div", "2": divisor}), node("image:text_as_image"), node("image:view")]
        cases.append({
            "name": name, "nodes": nodes, "runNode": 1,
            "edges": [{"from": i, "output": 0, "to": i + 1, "input": 0} for i in range(len(nodes) - 1)],
        })
    return cases


def incremental_case():
    # Edit each branch of a saved graph while keeping the other branch connected.
    return {
        "nodes": [node("utility:percent", {"0": v}) for v in (20, 0, 0, 75)],
        "edges": [{"from": i, "output": 0, "to": i + 1, "input": 0} for i in (0, 1)],
        "edits": [{"node": 0, "input": 0, "value": 30}, {"node": 3, "input": 0, "value": 55}],
    }


def timing_chain(path: Path, count: int):
    # A source and a connected line of numeric inputs; each graph has n-1 wires.
    nodes = []
    edges = []
    for index in range(count):
        target = str(UUID(int=index + 1))
        schema = "chainner:utility:percent"
        nodes.append({"id": target, "type": "regularNode", "position": {"x": index * 300, "y": 0},
                      "data": {"id": target, "schemaId": schema, "inputData": {"0": 20}}})
        if index:
            source = nodes[-2]["id"]
            edges.append({"id": f"e{index}", "type": "main", "source": source, "target": target,
                          "sourceHandle": f"{source}-0", "targetHandle": f"{target}-0", "data": {}})
    path.write_text(json.dumps({"version": "0.3.14", "content": {"nodes": nodes, "edges": edges,
                    "viewport": {"x": 0, "y": 0, "zoom": 1}}, "migration": 47}), encoding="utf-8")
