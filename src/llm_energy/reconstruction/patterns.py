"""Semantic-unit recognition; candidates alone do not change energy."""

import math


def recoverable_linear_pairs(nodes):
    idx = {n["op_id"]: n for n in nodes}
    pairs = []
    for mat in nodes:
        if mat["op_type"] != "GEMM":
            continue
        original = mat.get("metadata", {}).get("onnx_op_type")
        if original is not None and original != "MatMul":
            continue
        children = [idx[c] for c in mat.get("children", []) if c in idx]
        if len(children) != 1 or children[0]["op_type"] != "ADD":
            continue
        add = children[0]
        if set(p for p in add.get("parents", []) if p in idx) != {mat["op_id"]}:
            continue
        mi = mat.get("input_tensors", [])
        mo = mat.get("output_tensors", [])
        ai = add.get("input_tensors", [])
        ao = add.get("output_tensors", [])
        if len(mi) != 2 or len(mo) != 1 or len(ai) != 2 or len(ao) != 1:
            continue
        a, w = mi[0]["shape"], mi[1]["shape"]
        output = mo[0]["shape"]
        if len(a) < 2 or len(w) != 2 or not output or output != ao[0]["shape"]:
            continue
        if a[-1] != w[0] or output[-1] != w[1] or a[:-1] != output[:-1]:
            continue
        shapes = [t["shape"] for t in ai]
        if shapes.count(output) != 1 or shapes.count([output[-1]]) != 1:
            continue
        dtypes = {t.get("dtype") for t in mi + mo + ai + ao}
        if len(dtypes) != 1 or next(iter(dtypes)) not in {
            "float16",
            "bfloat16",
            "float32",
            "float64",
        }:
            continue
        pairs.append((mat["op_id"], add["op_id"]))
    return pairs


def recognize_semantic_units(nodes):
    idx = {n["op_id"]: n for n in nodes}
    found = []
    aliases = {
        "rmsnorm_standard": "rms_standard",
        "rmsnorm_gemma_order": "rms_gemma",
        "masked_attention_core": "masked_attention",
        "swiglu_activation": "swiglu",
        "geglu_tanh_activation": "geglu_tanh",
        "rope_rotate_half": "rope",
        "residual_add_rmsnorm_standard": "residual_rms_standard",
        "residual_add_rmsnorm_gemma_order": "residual_rms_gemma",
    }

    def parents(n, kind=None):
        return [
            idx[p]
            for p in n.get("parents", [])
            if p in idx and (kind is None or idx[p]["op_type"] == kind)
        ]

    def children(n, kind=None):
        return [
            idx[c]
            for c in n.get("children", [])
            if c in idx and (kind is None or idx[c]["op_type"] == kind)
        ]

    def unique(values):
        return values[0] if len(values) == 1 else None

    def walk(root, types):
        chain = [root]
        for typ in types:
            nxt = unique(children(chain[-1], typ))
            if nxt is None:
                return None
            chain.append(nxt)
        return chain

    def add(kind, members, outputs=None, **extra):
        ids = [n["op_id"] for n in members]
        outputs = set(outputs or [ids[-1]])
        outside = {
            nid: sorted(set(c["op_id"] for c in children(idx[nid])) - set(ids))
            for nid in ids
            if nid not in outputs
        }
        outside = {nid: cs for nid, cs in outside.items() if cs}
        rec = {
            "kind": aliases.get(kind, kind),
            "members": ids,
            "output_nodes": sorted(outputs),
            "external_intermediate_users": outside,
            "role": "semantic candidate only; no automatic energy replacement",
            **extra,
        }
        if not any(
            r["kind"] == rec["kind"] and set(r["members"]) == set(ids) for r in found
        ):
            found.append(rec)
        return rec

    # RMS variants: verify that the squared value and the normalizing multiply share x.
    for root in nodes:
        if root["op_type"] != "POW":
            continue
        for tail, kind in [
            (
                ["REDUCEMEAN", "ADD", "SQRT", "RECIPROCAL", "MUL", "CAST", "MUL"],
                "rmsnorm_standard",
            ),
            (
                ["REDUCEMEAN", "ADD", "SQRT", "RECIPROCAL", "MUL", "MUL", "CAST"],
                "rmsnorm_gemma_order",
            ),
        ]:
            chain = walk(root, tail)
            source = unique(parents(root))
            if (
                not chain
                or source is None
                or source["op_id"] not in chain[5].get("parents", [])
            ):
                continue
            members = ([source] if source["op_type"] == "CAST" else []) + chain
            add(kind, members)
            original = (
                unique(parents(source)) if source["op_type"] == "CAST" else source
            )
            if (
                original
                and original["op_type"] == "ADD"
                and len(parents(original)) == 2
            ):
                shapes = [t["shape"] for t in original["input_tensors"]]
                if (
                    len(shapes) == 2
                    and shapes[0] == shapes[1] == original["output_tensors"][0]["shape"]
                ):
                    add(
                        "residual_add_" + kind,
                        [original] + members,
                        outputs=[original["op_id"], members[-1]["op_id"]],
                        residual_output_must_be_preserved=True,
                    )
    # OPT's normalization is already a native graph node, not a missing decomposed chain.
    for n in nodes:
        if n["op_type"] == "LAYER_NORM":
            add("native_layernorm", [n], existing_calibrated_entry="LAYER_NORM")
            direct = unique(parents(n))
            bridge = []
            if direct and direct["op_type"] == "RESHAPE":
                before_shape = direct["input_tensors"][0]["shape"]
                after_shape = direct["output_tensors"][0]["shape"]
                if before_shape[-1] == after_shape[-1] and math.prod(
                    before_shape
                ) == math.prod(after_shape):
                    bridge = [direct]
                    direct = unique(parents(direct))
            predecessor = direct if direct and direct["op_type"] == "ADD" else None
            if predecessor and len(parents(predecessor)) == 2:
                shapes = [t["shape"] for t in predecessor["input_tensors"]]
                if len(shapes) == 2 and shapes[0] == shapes[1]:
                    add(
                        "add_native_layernorm",
                        [predecessor] + bridge + [n],
                        outputs=[
                            predecessor["op_id"],
                            *[b["op_id"] for b in bridge],
                            n["op_id"],
                        ],
                        source_role=(
                            "embedding_sum"
                            if all(
                                p["op_type"] == "EMBEDDING"
                                for p in parents(predecessor)
                            )
                            else "residual_sum"
                        ),
                        shape_bridge_note="reshape preserves total elements and normalized last axis; materialization not inferred",
                    )
    attention_mask_ids = set()
    for n in nodes:
        if n["op_type"] not in {"GEMM", "BMM"}:
            continue
        chain = walk(n, ["ADD", "SOFTMAX", "ISNAN", "WHERE"])
        if not chain or chain[2]["op_id"] not in chain[4].get("parents", []):
            continue
        end = unique(
            [c for c in children(chain[-1]) if c["op_type"] in {"GEMM", "BMM"}]
        )
        if end:
            add(
                "masked_attention_core",
                chain + [end],
                scope_note="score matmul + mask add + safe softmax decomposition + context matmul; scale/layout surrounding nodes not included",
            )
            attention_mask_ids.add(chain[1]["op_id"])
    # SwiGLU: gate*sigmoid(gate), then multiply by the other projection.
    for sig in nodes:
        if sig["op_type"] != "SIGMOID":
            continue
        gate = unique(parents(sig, "GEMM"))
        if gate is None:
            continue
        silu = unique(
            [c for c in children(sig, "MUL") if gate["op_id"] in c.get("parents", [])]
        )
        if silu is None:
            continue
        for end in children(silu, "MUL"):
            up = unique(
                [p for p in parents(end, "GEMM") if p["op_id"] != gate["op_id"]]
            )
            if (
                up
                and set(gate.get("parents", [])) == set(up.get("parents", []))
                and gate.get("parents")
            ):
                add(
                    "swiglu_activation",
                    [sig, silu, end],
                    projection_inputs=[gate["op_id"], up["op_id"]],
                    formula="silu(gate) * up",
                )
    # Gemma's tanh-GELU is a branched DAG; preserve both uses of the gate tensor.
    for tanh in nodes:
        if tanh["op_type"] != "TANH":
            continue
        scale = unique(parents(tanh, "MUL"))
        addition = unique(parents(scale, "ADD")) if scale else None
        power_scale = unique(parents(addition, "MUL")) if addition else None
        power = unique(parents(power_scale, "POW")) if power_scale else None
        gate = unique(parents(power, "GEMM")) if power else None
        tail = walk(tanh, ["ADD", "MUL", "MUL", "MUL"])
        if (
            gate
            and tail
            and gate["op_id"] in addition.get("parents", [])
            and gate["op_id"] in tail[-2].get("parents", [])
        ):
            up = unique(
                [p for p in parents(tail[-1], "GEMM") if p["op_id"] != gate["op_id"]]
            )
            if (
                up
                and set(gate.get("parents", [])) == set(up.get("parents", []))
                and gate.get("parents")
            ):
                add(
                    "geglu_tanh_activation",
                    [power, power_scale, addition, scale] + tail,
                    projection_inputs=[gate["op_id"], up["op_id"]],
                    note="tanh-GELU-shaped DAG; scalar initializer values not retained in these graph JSONs",
                )
    # RoPE rotate-half shape: x*cos + cat(-x2,x1)*sin, with shared x verified by edges.
    for end in nodes:
        if end["op_type"] != "ADD" or len(parents(end, "MUL")) != 2:
            continue
        for rotary_mul in parents(end, "MUL"):
            cat = unique(parents(rotary_mul, "CAT"))
            if cat is None:
                continue
            negative = unique(parents(cat, "NEG"))
            first_slice = unique(parents(cat, "SLICE"))
            second_slice = unique(parents(negative, "SLICE")) if negative else None
            if first_slice is None or second_slice is None:
                continue
            source1, source2 = unique(parents(first_slice)), unique(
                parents(second_slice)
            )
            other_mul = next(
                p for p in parents(end, "MUL") if p["op_id"] != rotary_mul["op_id"]
            )
            if (
                source1
                and source2
                and source1["op_id"] == source2["op_id"]
                and source1["op_id"] in other_mul.get("parents", [])
            ):
                if (
                    cat["output_tensors"][0]["shape"]
                    == source1["output_tensors"][0]["shape"]
                ):
                    add(
                        "rope_rotate_half",
                        [
                            first_slice,
                            second_slice,
                            negative,
                            cat,
                            other_mul,
                            rotary_mul,
                            end,
                        ],
                        input_source=source1["op_id"],
                        note="slice boundaries, concat order and position constants need source/runtime confirmation",
                    )
    return found
