"""Run the Electron/native evaluator comparison on the same schemas and graphs."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

from cases import editor_graph_cases, incremental_case, regex_cases, timing_chain, validity_cases, wired
from compare import Row, compare_arithmetic, compare_catalog, compare_chains, compare_doc_search, compare_doc_types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "native/build-app"
OUT = BUILD / "parity"
CATALOG = OUT / "catalog.json"
TEST = BUILD / "chainner_app_tests.exe"
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CAT_ROWS = ("output labels", "output label observations", "default rows and options", "single control rows and options",
            "double control rows and options", "connected visible rows", "node validity and message",
            "single connections", "sequence connections", "source pairs",
            "single refusal text", "sequence refusal text", "pair refusal text")
CHAIN_ROWS = ("chain links", "chain offers", "chain validity")
SAMPLE_ROWS = ("cross-input and stored validity", "regex results", "allowed regex widening")
EDITOR_GRAPH_ROWS = tuple(case["name"] for case in editor_graph_cases())
MATH_ROWS = ("arithmetic", "allowed log and fractional power")
DOC_SEARCH_ROWS = ("docs search order", "docs search scores")
DOC_PREVIEW_ROWS = ("docs preview geometry", "docs preview output tags")
DOC_TYPE_ROWS = ("docs type text", "docs condition text")
CATEGORIES = {
    "navi-core": ("Navi expressions and operations",),
    "navi-nodes": ("chaiNNer built-ins", "editor regex boundaries", "node function instances"),
    "catalog": CAT_ROWS, "chains": CHAIN_ROWS, "validity": ("node validity and message", SAMPLE_ROWS[0]),
    "connections": ("single connections", "sequence connections", "source pairs", "chain offers", "drag-to-pane menus"),
    "menus": ("drag-to-pane menus",),
    "refusal-text": ("single refusal text", "sequence refusal text", "pair refusal text"),
    "arithmetic": MATH_ROWS, "regex": SAMPLE_ROWS[1:], "validity-timing": ("validity-timing", "linear scaling"),
    "chain-meaning": ("chain-meaning",),
    "editor-graph": EDITOR_GRAPH_ROWS,
    "docs-search": DOC_SEARCH_ROWS,
    "docs-preview": DOC_PREVIEW_ROWS,
    "docs-types": DOC_TYPE_ROWS,
}
ORDER = (*CAT_ROWS, *CHAIN_ROWS, "drag-to-pane menus", *SAMPLE_ROWS, *EDITOR_GRAPH_ROWS, *MATH_ROWS, "Navi expressions and operations",
         "chaiNNer built-ins", "editor regex boundaries", "node function instances", "incremental edits", "validity-timing", "linear scaling",
         "chain-meaning", *DOC_SEARCH_ROWS, *DOC_PREVIEW_ROWS, *DOC_TYPE_ROWS)
ALLOWED = {"allowed regex widening", "allowed log and fractional power"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def find_runner():
    explicit = os.environ.get("CHAINNER_JOB_RUNNER")
    if not explicit:
        raise RuntimeError("Set CHAINNER_JOB_RUNNER to the guarded job runner")
    return Path(explicit).resolve(strict=True)


def node_binary():
    wanted = (ROOT / ".nvmrc").read_text().strip().lstrip("v").split(".")[0]
    candidates = [os.environ.get("CHAINNER_PARITY_NODE")]
    nvm = os.environ.get("NVM_HOME")
    if nvm:
        candidates.extend(str(p / "node.exe") for p in sorted(Path(nvm).glob(f"v{wanted}.*"), reverse=True))
    candidates.append(shutil.which("node"))
    for candidate in filter(None, candidates):
        if Path(candidate).is_file():
            version = subprocess.check_output([candidate, "--version"], text=True, creationflags=FLAGS,
                                              stdin=subprocess.DEVNULL).strip()
            if version.removeprefix("v").split(".")[0] == wanted:
                return candidate
    raise RuntimeError(f"Set CHAINNER_PARITY_NODE to the installed Node {wanted} executable")


def command(name, *args, env=None):
    log = OUT / (name + ".log")
    with log.open("wb") as stream:
        result = subprocess.run([str(a) for a in args], cwd=ROOT, stdin=subprocess.DEVNULL, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, creationflags=FLAGS, timeout=1400)
    if result.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-18:]
        raise RuntimeError(f"{name} exited {result.returncode}\n" + "\n".join(tail) + f"\nFull log: {log}")
    return log


def prepare(runner, node):
    if not (BUILD / "CMakeCache.txt").is_file():
        command("configure", "cmake", "-S", ROOT / "native/app", "-B", BUILD, "-G", "Ninja",
                f"-DCMAKE_TOOLCHAIN_FILE={ROOT / 'native/toolchain.cmake'}", "-DCMAKE_BUILD_TYPE=Release")
    command("build", "cmake", "--build", BUILD, "--target", "chainner_app_tests", "--parallel", "6")
    modules = next((p / "node_modules" for p in [ROOT, *ROOT.parents] if (p / "node_modules/typescript").is_dir()), None)
    if modules is None:
        raise RuntimeError("The reference needs the existing node_modules for this checkout")
    runtime = os.environ.get("CHAINNER_CATALOG_PYTHON", str(runner.parents[1] / "release-env/venv/Scripts/python.exe"))
    scripts = ROOT / "native/tools"
    env = {k: v for k, v in os.environ.items() if k.upper() not in
           {"PYTHONHOME", "PYTHONPATH", "PYTHONPLATLIBDIR", "PYTHONSAFEPATH"}}
    env["PYTHONNOUSERSITE"] = "1"
    for kind in ("full", "fresh"):
        command("capture-" + kind, runtime, "-B", scripts / "build_editor_catalog.py",
                "--capture", kind, "--output", OUT / (kind + ".json"), env=env)
    merged = OUT / "merged.json"
    command("merge-catalog", runtime, "-B", scripts / "stage_editor_catalog.py", "--base", OUT / "fresh.json",
            "--snapshot", OUT / "full.json", "--output", merged, env=env)
    command("embed-types", node, ROOT / "native/app/tools/extract_run_semantics.cjs", "--input", merged,
            "--embed-into", CATALOG, "--node-modules", modules, "--repo-root", ROOT)
    schemas = [s["schemaId"] for s in read(CATALOG)["nodes"]]
    if sorted(schemas) != sorted((scripts / "release-node-ids.txt").read_text().split()):
        raise ValueError("Captured schemas differ from the release catalog")


def reference(node, name, script, catalog, *args):
    output = OUT / (name + ".json")
    command(name, node, HERE / "worker.cjs", HERE / script, "--catalog", catalog, *args, "--out", output)
    return output


def quick_catalog(sources):
    full = read(CATALOG)
    ids = {s["schemaId"] for s in sources}
    ids.update(n["schemaId"] for sample in validity_cases() + regex_cases() + editor_graph_cases()
               for n in sample["nodes"])
    ids.update("chainner:" + s for s in ("utility:math", "utility:math_round", "utility:pass_through",
                                         "image:gamma", "image:resize", "vapoursynth:split_planes", "image:save"))
    full["nodes"] = [s for s in full["nodes"] if s["schemaId"] in ids]
    meta = full["editorCatalog"]
    meta["stagedEditOnlySchemaIds"] = [s for s in meta["stagedEditOnlySchemaIds"] if s in ids]
    manifest = full["runSemantics"]
    manifest["schemas"] = {s: v for s, v in manifest["schemas"].items() if s in ids}
    manifest["schemaCount"] = len(manifest["schemas"])
    manifest["passthroughCount"] = sum(v["passthrough"] is not None for v in manifest["schemas"].values())
    output = OUT / "quick-catalog.json"
    write(output, full)
    return output


def observations(catalog, samples, name):
    inputs = OUT / (name + "-inputs.json")
    output = OUT / (name + "-native.json")
    write(inputs, samples)
    command(name + "-native", TEST, "type-samples", catalog, inputs, output)
    return inputs, read(output)


def benchmark(rows, quick):
    def measure(path, count, edges=None):
        log = command(f"timing-{count}", TEST, "validity-timing", CATALOG, path, 11)
        output = log.read_text()
        graph = re.search(r"Chain: (\d+) nodes, (\d+) edges", output)
        if not graph or int(graph[1]) != count or (edges is not None and int(graph[2]) != edges):
            raise ValueError(f"Unexpected graph in {log}")
        times = [float(x) for x in re.findall(r"Pass \d+: ([\d.eE+-]+) ms", output)]
        if len(times) != 11:
            raise ValueError(f"Missing timing samples in {log}")
        private = re.search(r"Graph and evaluated state: (-?\d+) private bytes", output)
        if not private:
            raise ValueError(f"Missing private bytes in {log}")
        size = int(private[1])
        return statistics.median(times[1:]), size

    elapsed, _ = measure(ROOT / "tests/data/big ol test.chn", 21)
    timing = rows["validity-timing"]
    timing.check("21-node pass <= 0.195 ms", True, elapsed <= 0.195)
    timing.detail = f"21 nodes, {elapsed:.5f} ms"
    series = []
    for count in ((100, 200) if quick else (500, 1000, 2000)):
        chain = OUT / f"line-{count}.chn"
        timing_chain(chain, count)
        ms, private = measure(chain, count, count - 1)
        series.append({"nodes": count, "edges": count - 1, "ms": ms, "usPerNode": ms * 1000 / count,
                       "privateBytesPerNode": private / count})
    last = series[-1]
    write(OUT / ("timing-quick.json" if quick else "timing.json"), {"smallMs": elapsed, "line": series})
    scaling = rows["linear scaling"]
    scaling.cases = len(series)
    scaling.detail = ", ".join(f"{s['nodes']}={s['usPerNode']:.2f} us/node" for s in series)
    scaling.detail += f", {last['privateBytesPerNode']:.0f} B/node"
    # A trend across all three sizes distinguishes increasing unit cost from one noisy midpoint.
    costs = [s["usPerNode"] for s in series]
    if len(costs) == 3 and costs[0] < costs[1] < costs[2] and costs[2] > 1.5 * costs[0]:
        scaling.differences = 1


def meaning(rows):
    output = OUT / "meaning"
    files = sorted((ROOT / "tests/data").glob("*.chn"))
    if not files:
        raise ValueError("No reference chain files")
    command("meaning", TEST, "chain-meaning", CATALOG, output, *files)
    hashes = {p.name: hashlib.sha256((output / (p.name + ".native.json")).read_bytes()).hexdigest() for p in files}
    write(OUT / "chain-meaning-sha256.json", hashes)
    original = read(HERE / "chain-meaning-sha256.json")
    for name in sorted(hashes.keys() | original.keys()):
        rows["chain-meaning"].check(name, original.get(name), hashes.get(name))


def run(args, runner):
    OUT.mkdir(exist_ok=True, parents=True)
    node = node_binary()
    prepare(runner, node)
    rows = defaultdict(Row)
    selected = set(CATEGORIES.get(args.category, (args.category,))) if args.category else set(ORDER)
    singles = read(HERE / "sources.json")
    sequences = read(HERE / "sources-iterated.json")
    sources = singles + sequences
    catalog = quick_catalog(sources) if args.quick else CATALOG
    if selected.intersection(DOC_SEARCH_ROWS):
        queries = OUT / "docs-queries.json"
        expected = reference(node, "reference-docs-search", "docs-search.cjs", CATALOG,
                             "--queries", queries, "--quick", str(args.quick).lower())
        actual = OUT / "native-docs-search.jsonl"
        command("native-docs-search", TEST, "docs-search", CATALOG, queries, actual)
        with expected.open(encoding="utf-8") as left, actual.open(encoding="utf-8") as right:
            for query, ref_line, native_line in zip(read(queries), left, right, strict=True):
                ref, native = json.loads(ref_line), json.loads(native_line)
                compare_doc_search(rows, query, ref, native)
    if selected.intersection(CATEGORIES["navi-nodes"]):
        vectors = reference(node, "reference-functions", "node-vectors.cjs", catalog)
        native = OUT / "native-functions.json"
        command("native-functions", TEST, "navi-nodes", catalog, vectors, native)
        expected, observed = read(vectors), read(native)
        for case, actual in zip(expected["rows"], observed["rows"], strict=True):
            key = [case["schemaId"], case["kind"], case.get("assigned"), case.get("narrow"), case.get("iter")]
            rows["node function instances"].check(key, case["expected"], actual)
        for case, actual in zip(expected["expressions"], observed["expressions"], strict=True):
            category = "editor regex boundaries" if case.get("group") == "regex-boundary" else "chaiNNer built-ins"
            rows[category].check(case["expression"], case["expected"], actual)
    if "Navi expressions and operations" in selected:
        vectors = reference(node, "reference-navi", "navi-vectors.cjs", catalog)
        native = OUT / "native-navi.json"
        command("native-navi", TEST, "navi-vectors", vectors, native)
        for case, actual in zip(read(vectors)["rows"], read(native), strict=True):
            rows["Navi expressions and operations"].check((case["op"], case["operands"]), case["expected"], actual)
    if selected.intersection(CAT_ROWS):
        all_sources = OUT / "all-sources.json"
        write(all_sources, sources)
        ref = reference(node, "reference-catalog", "catalog.cjs", catalog,
                        "--sources", all_sources, "--pairs", HERE / "pairs.json")
        other = OUT / "native-catalog.json"
        command("native-catalog", TEST, "catalog-dump", catalog, other, all_sources, HERE / "pairs.json")
        compare_catalog(rows, read(ref), read(other), {s["name"] for s in singles})
    if selected.intersection(DOC_TYPE_ROWS):
        expected = reference(node, "reference-docs-types", "docs-types.cjs", CATALOG)
        actual = OUT / "native-docs-types.json"
        command("native-docs-types", TEST, "docs-types", CATALOG, actual)
        compare_doc_types(rows, read(expected), read(actual))
    if selected.intersection(DOC_PREVIEW_ROWS):
        if selected.intersection(CAT_ROWS) and catalog == CATALOG:
            preview_reference = OUT / "reference-catalog.json"
        else:
            preview_reference = reference(node, "reference-docs-preview", "catalog.cjs", CATALOG, "--defaults", "1")
        dump = OUT / "native-docs-preview.json"
        command("native-docs-preview", TEST, "docs-preview", CATALOG, dump)
        native_preview = read(dump)
        for schema_id, ref_node in read(preview_reference)["nodes"].items():
            preview = native_preview[schema_id]
            for scale in ("100", "150"):
                sample = preview[scale]
                rows["docs preview geometry"].check((schema_id, scale), sample["canvas"], sample["preview"])
            tags = dict(preview["outputs"])
            for port, reference_tags in ref_node["base"]["outputs"]:
                rows["docs preview output tags"].check((schema_id, port), reference_tags or [], tags[port])
    if selected.intersection(CHAIN_ROWS):
        chains = OUT / "chains.json"
        ref = reference(node, "reference-chains", "chains.cjs", catalog, "--chains", chains, "--sources",
                        f"{HERE / 'sources.json'},{HERE / 'sources-iterated.json'}", "--limit", 14 if args.quick else 700)
        other = OUT / "native-chains.json"
        command("native-chains", TEST, "chain-dump", catalog, chains, other)
        compare_chains(rows, read(chains), read(ref), read(other))
    if "drag-to-pane menus" in selected:
        drags = HERE / "drags.json"
        queries = OUT / "empty-queries.txt"
        queries.write_text("", encoding="utf-8")
        expected = read(reference(node, "reference-menus", "menus.cjs", CATALOG, "--drags", drags))
        actual = OUT / "native-menus.json"
        command("native-menus", TEST, "pane-search", CATALOG, queries, drags, actual)
        for case, ref, native in zip(read(drags), expected, read(actual)["drags"], strict=True):
            rows["drag-to-pane menus"].check(case["name"], ref, native)
    if selected.intersection((*SAMPLE_ROWS, *EDITOR_GRAPH_ROWS)):
        cases = validity_cases() + regex_cases() if selected.intersection(SAMPLE_ROWS) else []
        cases.extend(case for case in editor_graph_cases() if case["name"] in selected)
        inputs, observed = observations(catalog, cases, "samples")
        expected = read(reference(node, "reference-samples", "chains.cjs", catalog, "--samples", inputs))
        for case, left, right in zip(cases, expected, observed, strict=True):
            if "runNode" in case:
                # Compare the node's diagnosis within Run's localized dialog and category heading.
                reason = "valid" if right["ok"] else right["error"]
                if not right["ok"] and len(reason.splitlines()) == 2:
                    title = f": {left['nodeName']}: "
                    if title in reason:
                        reason = reason.split(title, 1)[1]
                rows[case["name"]].check(case["name"], left["reason"], reason)
                continue
            if "proposed" in case or "visibleInput" in case:
                rows[case["name"]].check(case["name"], left, right)
                continue
            schema = case["nodes"][-1]["schemaId"]
            if not schema.startswith("chainner:utility:regex_"):
                rows[SAMPLE_ROWS[0]].check(case, left["validity"], right["validity"])
                continue
            if "text" not in left:
                raise ValueError(f"Reference regex fixture produced no literal for {schema}")
            if right.get("anyText") and "text" not in right and right["validity"] == left["validity"]:
                rows["allowed regex widening"].check(schema, left["text"], "string")
                rows["regex results"].cases += 1
            else:
                rows["regex results"].check(schema, (left["text"], left["validity"]), (right.get("text"), right["validity"]))
    if "incremental edits" in selected:
        inputs, actual = observations(catalog, [incremental_case()], "edits")
        expected = read(reference(node, "reference-edits", "chains.cjs", catalog, "--samples", inputs))
        for edit, (before, after) in enumerate(zip(expected[0], actual[0], strict=True)):
            for index, (reference_node, native_node) in enumerate(zip(before, after, strict=True)):
                rows["incremental edits"].check([edit, index], reference_node, native_node)
    if selected.intersection(MATH_ROWS):
        ref = read(reference(node, "reference-math", "arithmetic.cjs", catalog))
        _, native = observations(catalog, [wired({"schemaId": r["schemaId"], "inputs": r["inputs"]}) for r in ref], "math")
        compare_arithmetic(rows, ref, native)
    if selected.intersection(CATEGORIES["validity-timing"]):
        benchmark(rows, args.quick)
    if "chain-meaning" in selected:
        meaning(rows)
    suffix = ("-quick" if args.quick else "") + ("-" + args.category.replace(" ", "-") if args.category else "")
    write(OUT / f"results{suffix}.json", {name: asdict(rows[name]) for name in ORDER if name in selected})
    print("Category                         | Cases                                                         | Differences")
    print("---------------------------------|---------------------------------------------------------------|------------")
    for name in ORDER:
        if name in selected:
            r = rows[name]
            label = f"{r.cases:,}" + (f" ({r.detail})" if r.detail else "")
            print(f"{name:<32} | {label:<61} | {r.differences:,}")
    return int(any(rows[name].differences for name in selected - ALLOWED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="Use a smaller schema and graph corpus")
    size.add_argument("--all", action="store_true", help="Run the full corpus (default)")
    names = {name.replace(" ", "-"): name for name in ORDER} | {k: k for k in CATEGORIES}
    parser.add_argument("--category", choices=sorted(names))
    args = parser.parse_args()
    runner = find_runner()
    if os.environ.get("CHAINNER_PARITY_GUARDED") != str(Path(__file__).resolve()):
        python = runner.parents[2] / ".venv/Scripts/python.exe"
        env = dict(os.environ, CHAINNER_PARITY_GUARDED=str(Path(__file__).resolve()),
                   VK_LOADER_DRIVERS_DISABLE="*", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([python, runner, "--timeout", "25", "--mem", "12", "--",
                               sys.executable, "-B", Path(__file__).resolve(), *sys.argv[1:]],
                              env=env, cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=FLAGS).returncode
    args.category = names.get(args.category)
    return run(args, runner)


if __name__ == "__main__":
    sys.exit(main())
