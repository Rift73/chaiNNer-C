#!/usr/bin/env python3
"""Merge an explicit raw /nodes base capture with a same-release editing snapshot
(raw /nodes or {key, nodes, packages} uiCache) into an atomic offline editor catalog.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import cast

_VERSION_KEYS = ("version", "releaseVersion", "backendVersion")
_UI_CACHE_KEYS = frozenset({"key", "nodes", "packages"})


class StagingError(ValueError):
    pass


def _json_equal(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return not (math.isnan(a) or math.isnan(b)) and a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _json_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == len(b) and all(
            k in b and _json_equal(v, b[k]) for k, v in a.items()
        )
    return False


def _diff_keys(a: dict[str, object], b: dict[str, object]) -> list[str]:
    return [k for k in a if k not in b or not _json_equal(a[k], b[k])] + [
        k for k in b if k not in a
    ]


def read_payload(path: Path, label: str, *, allow_ui_cache: bool) -> dict[str, object]:
    if not path.is_file():
        raise StagingError(f"{label}: file not found: {path}")
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StagingError(f"{label}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StagingError(f"{label}: root must be a JSON object.")
    root = cast("dict[str, object]", raw)

    if allow_ui_cache and frozenset(root) == _UI_CACHE_KEYS:
        key_val = root["key"]
        if not isinstance(key_val, str) or not key_val.strip():
            raise StagingError(f"{label}.key: expected non-empty string.")
        pkgs = root["packages"]
        if not isinstance(pkgs, list) or not all(isinstance(p, dict) for p in pkgs):
            raise StagingError(f"{label}.packages: expected array of objects.")
        nodes_obj = root["nodes"]
        if not isinstance(nodes_obj, dict):
            raise StagingError(f"{label}.nodes: expected /nodes object.")
        payload = cast("dict[str, object]", nodes_obj)
    elif "nodes" in root and "categories" in root:
        payload = root
    else:
        fmt = (
            "raw /nodes or {key,nodes,packages} cache"
            if allow_ui_cache
            else "raw /nodes"
        )
        raise StagingError(f"{label}: expected {fmt}.")

    if not isinstance(payload.get("nodes"), list) or not isinstance(
        payload.get("categories"), list
    ):
        raise StagingError(f"{label}: requires 'nodes' and 'categories' arrays.")
    if "complete" in payload and payload["complete"] is not True:
        raise StagingError(f"{label}: refusing incomplete /nodes capture.")
    if not allow_ui_cache and "editorCatalog" in payload:
        raise StagingError(
            f"{label}: base must be a raw /nodes capture without editorCatalog."
        )
    return payload


def _declared_version(payload: dict[str, object], label: str) -> str | None:
    found: str | None = None
    sources: list[tuple[str, object]] = [
        (k, payload[k])
        for k in _VERSION_KEYS
        if k in payload and payload[k] is not None
    ]
    ec = payload.get("editorCatalog")
    if ec is not None:
        if not isinstance(ec, dict):
            raise StagingError(f"{label}.editorCatalog: expected JSON object.")
        if ec.get("releaseVersion") is not None:
            sources.append(("editorCatalog.releaseVersion", ec["releaseVersion"]))
    for field, val in sources:
        if not isinstance(val, str) or not val.strip():
            raise StagingError(f"{label}.{field}: expected non-empty string.")
        ver = val.strip()
        if found is not None and found != ver:
            raise StagingError(f"{label}: conflicting versions ({found!r} vs {ver!r}).")
        found = ver
    return found


def _index_by_id(
    raw_items: object, id_key: str, ctx: str
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    if not isinstance(raw_items, list):
        raise StagingError(f"{ctx}: expected JSON array.")
    items: list[dict[str, object]] = []
    by_id: dict[str, dict[str, object]] = {}
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise StagingError(f"{ctx}[{idx}]: expected JSON object.")
        obj = cast("dict[str, object]", entry)
        oid = obj.get(id_key)
        if not isinstance(oid, str) or not oid.strip():
            raise StagingError(f"{ctx}[{idx}].{id_key}: expected non-empty string.")
        if oid in by_id:
            raise StagingError(f"{ctx}: duplicate {id_key} {oid!r}.")
        items.append(obj)
        by_id[oid] = obj
    return items, by_id


def _merge_ordered(
    base_items: list[dict[str, object]],
    snap_items: list[dict[str, object]],
    id_key: str,
) -> list[dict[str, object]]:
    base_pos = {str(item[id_key]): i for i, item in enumerate(base_items)}
    buckets: list[list[dict[str, object]]] = [[] for _ in range(len(base_items) + 1)]
    pending: list[dict[str, object]] = []
    for item in snap_items:
        pos = base_pos.get(str(item[id_key]))
        if pos is None:
            pending.append(item)
        elif pending:
            buckets[pos].extend(pending)
            pending = []
    if pending:
        buckets[len(base_items)].extend(pending)

    out: list[dict[str, object]] = []
    for i, base_item in enumerate(base_items):
        out.extend(buckets[i])
        out.append(base_item)
    out.extend(buckets[len(base_items)])
    return out


def merge_catalogs(
    base: dict[str, object], snap: dict[str, object]
) -> tuple[dict[str, object], int, int]:
    base_ver = _declared_version(base, "base")
    snap_ver = _declared_version(snap, "snapshot")
    if base_ver is not None and snap_ver is not None and base_ver != snap_ver:
        raise StagingError(
            f"Release mismatch: base={base_ver!r} vs snapshot={snap_ver!r}."
        )
    release_ver = base_ver or snap_ver
    require_full_base_coverage = base_ver is None or snap_ver is None

    reserved = {"nodes", "categories", "categoriesMissingNodes", "editorCatalog"}
    for key, val in base.items():
        if key not in reserved and key in snap and not _json_equal(val, snap[key]):
            raise StagingError(f"Conflicting shared top-level field {key!r}.")

    base_cats, base_cat_map = _index_by_id(base["categories"], "id", "base.categories")
    snap_cats, snap_cat_map = _index_by_id(
        snap["categories"], "id", "snapshot.categories"
    )
    if require_full_base_coverage:
        missing_cats_base = [cid for cid in base_cat_map if cid not in snap_cat_map]
        if missing_cats_base:
            head = ", ".join(missing_cats_base[:10])
            tail = (
                f" (+{len(missing_cats_base) - 10} more)"
                if len(missing_cats_base) > 10
                else ""
            )
            raise StagingError(
                f"Unversioned snapshot missing {len(missing_cats_base)} baseline category(ies): {head}{tail}"
            )
    merged_cat_map: dict[str, dict[str, object]] = {}
    for cid, bcat in base_cat_map.items():
        scat = snap_cat_map.get(cid)
        if scat is None:
            continue
        b_meta = {k: v for k, v in bcat.items() if k != "groups"}
        s_meta = {k: v for k, v in scat.items() if k != "groups"}
        if diffs := _diff_keys(b_meta, s_meta):
            raise StagingError(f"Conflicting category {cid!r} on {', '.join(diffs)}.")
        b_grps, b_gmap = _index_by_id(
            bcat.get("groups", []), "id", f"base.categories[{cid}].groups"
        )
        s_grps, s_gmap = _index_by_id(
            scat.get("groups", []), "id", f"snapshot.categories[{cid}].groups"
        )
        if require_full_base_coverage:
            missing_grps = [gid for gid in b_gmap if gid not in s_gmap]
            if missing_grps:
                head = ", ".join(missing_grps[:10])
                tail = (
                    f" (+{len(missing_grps) - 10} more)"
                    if len(missing_grps) > 10
                    else ""
                )
                raise StagingError(
                    f"Unversioned snapshot missing {len(missing_grps)} baseline nodeGroup(s) "
                    f"in category {cid!r}: {head}{tail}"
                )
        for gid, bg in b_gmap.items():
            if gid in s_gmap and (gdiffs := _diff_keys(bg, s_gmap[gid])):
                raise StagingError(
                    f"Conflicting nodeGroup {gid!r} in {cid!r} on {', '.join(gdiffs)}."
                )
        merged_cat = dict(bcat)
        if "groups" in bcat or "groups" in scat:
            merged_cat["groups"] = _merge_ordered(b_grps, s_grps, "id")
        merged_cat_map[cid] = merged_cat

    merged_cats: list[dict[str, object]] = []
    cat_ids: set[str] = set()
    group_cat: dict[str, str] = {}
    for cat in _merge_ordered(base_cats, snap_cats, "id"):
        cid = str(cat["id"])
        final_cat = merged_cat_map.get(cid, cat)
        cat_ids.add(cid)
        if "groups" in final_cat:
            grps, _ = _index_by_id(
                final_cat["groups"], "id", f"categories[{cid}].groups"
            )
            for g in grps:
                gid = str(g["id"])
                if gid in group_cat:
                    raise StagingError(
                        f"Duplicate nodeGroup {gid!r} across categories."
                    )
                g_cat = g.get("category")
                if isinstance(g_cat, str) and g_cat and g_cat != cid:
                    raise StagingError(
                        f"nodeGroup {gid!r} category mismatch ({g_cat!r} vs {cid!r})."
                    )
                group_cat[gid] = cid
        merged_cats.append(final_cat)

    base_nodes, base_node_map = _index_by_id(base["nodes"], "schemaId", "base.nodes")
    snap_nodes, snap_node_map = _index_by_id(
        snap["nodes"], "schemaId", "snapshot.nodes"
    )
    if not base_nodes or not snap_nodes:
        raise StagingError(
            "Both base and snapshot must contain at least one node schema."
        )

    if require_full_base_coverage:
        missing_base_nodes = [sid for sid in base_node_map if sid not in snap_node_map]
        if missing_base_nodes:
            head = ", ".join(missing_base_nodes[:10])
            tail = (
                f" (+{len(missing_base_nodes) - 10} more)"
                if len(missing_base_nodes) > 10
                else ""
            )
            raise StagingError(
                f"Unversioned snapshot missing {len(missing_base_nodes)} baseline node schema(s): {head}{tail}"
            )

    conflicts = [
        f"{sid} ({', '.join(diffs)})"
        for sid, bnode in base_node_map.items()
        if sid in snap_node_map and (diffs := _diff_keys(bnode, snap_node_map[sid]))
    ]
    if conflicts:
        head = "; ".join(conflicts[:10])
        tail = f" (+{len(conflicts) - 10} more)" if len(conflicts) > 10 else ""
        raise StagingError(f"Conflicting shared node schema(s): {head}{tail}")

    merged_nodes = _merge_ordered(base_nodes, snap_nodes, "schemaId")
    staged_ids: list[str] = []
    cats_with_nodes: set[str] = set()
    for node in merged_nodes:
        sid = str(node["schemaId"])
        cat = node.get("category")
        if isinstance(cat, str) and cat:
            if cat not in cat_ids:
                raise StagingError(f"Node {sid!r} references unknown category {cat!r}.")
            cats_with_nodes.add(cat)
        ng = node.get("nodeGroup")
        if isinstance(ng, str) and ng:
            if ng not in group_cat:
                raise StagingError(f"Node {sid!r} references unknown nodeGroup {ng!r}.")
            if isinstance(cat, str) and cat and group_cat[ng] != cat:
                raise StagingError(
                    f"Node {sid!r} category {cat!r} mismatches nodeGroup {ng!r}."
                )
        if sid not in base_node_map:
            staged_ids.append(sid)

    missing_cats: list[str] = []
    for src, label in ((base, "base"), (snap, "snapshot")):
        raw_missing = src.get("categoriesMissingNodes")
        if raw_missing is None:
            continue
        if not isinstance(raw_missing, list) or not all(
            isinstance(c, str) and bool(c.strip()) for c in raw_missing
        ):
            raise StagingError(
                f"{label}.categoriesMissingNodes: expected string array."
            )
        for cid in cast("list[str]", raw_missing):
            if cid not in cats_with_nodes and cid not in missing_cats:
                missing_cats.append(cid)

    out: dict[str, object] = {}
    for k, v in base.items():
        if k == "nodes":
            out["nodes"] = merged_nodes
        elif k == "categories":
            out["categories"] = merged_cats
        elif k == "categoriesMissingNodes":
            out["categoriesMissingNodes"] = missing_cats
        else:
            out[k] = v
    for k, v in snap.items():
        if k not in out and k != "editorCatalog":
            out[k] = missing_cats if k == "categoriesMissingNodes" else v

    editor_meta: dict[str, object] = {"formatVersion": 1}
    if release_ver is not None:
        editor_meta["releaseVersion"] = release_ver
    editor_meta["stagedEditOnlySchemaIds"] = staged_ids
    out["editorCatalog"] = editor_meta
    return out, len(base_nodes), len(staged_ids)


def write_atomic(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage an offline editor catalog from a raw /nodes base and same-release snapshot."
    )
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    ns = parser.parse_args(argv)
    base_path: Path = ns.base
    snap_path: Path = ns.snapshot
    out_path: Path = ns.output

    try:
        base = read_payload(base_path, "base", allow_ui_cache=False)
        snap = read_payload(snap_path, "snapshot", allow_ui_cache=True)
        merged, base_count, staged_count = merge_catalogs(base, snap)
        write_atomic(out_path, merged)
    except (StagingError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Staged {out_path}: base={base_count}, staged_edit_only={staged_count}, total={base_count + staged_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
