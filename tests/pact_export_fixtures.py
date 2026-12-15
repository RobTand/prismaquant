"""Expand a small PACT assignment through the campaign exporter."""


def do_export(root, module, choices, *, routed, **settings):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_plan import export_plan, format_entry

    def save(name, doc):
        return write(root, name, codec.encoded(doc))
    fmts = set(choices.values())
    units = {m: dict(tensor=m+".weight", cols=256) for m in choices}
    block = dict(module=module, members=list(choices), candidate_formats=[[f, f] for f in sorted(fmts)])
    topo = dict(blocks=[block], fixed_wire_manifest={})
    topology = save("topology", topo)
    plan = dict(topology_sha256=topology["sha256"], format_entries={f: format_entry(f) for f in fmts},
                passthrough={}, fixed_entries={}, shared_files={}, fixed_members={}, **settings,
                producer_modules={} if routed else {module: module}, runtime_modules={module: module},
                source_keys={} if routed else {m: u["tensor"] for m, u in units.items()},
                expert_units=units if routed else {}, stacks={module: dict(source=module,
                    source_layout="unpacked_per_expert")} if routed else {})
    export_plan(dict(topology=topology, plan_inputs=save("plan", plan), assignment=save("choices", choices)), root, root)
    return plan, topo, codec_json(root / "plan.json")


def codec_json(path):
    from prismaquant.pact_campaign_io import campaign_json
    return campaign_json(path.read_bytes())
