#![forbid(unsafe_code)]
use serde_json::{Value, json};
use std::io::{self, Read};
use std::process::{Command, Output, Stdio};

fn run(mut input: impl Read) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_pact-solve-rs"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    io::copy(&mut input, &mut child.stdin.take().unwrap()).unwrap();
    child.wait_with_output().unwrap()
}

fn request() -> Value {
    let option = |name: &str, v: u32| {
        json!({
            "assignment":[["layer",name]], "amounts":[v,v,v], "phases":[v], "peaks":[0,0],
            "needs":[], "entry":[0], "exit":[0]
        })
    };
    json!({
        "schema":"prismaquant.pact_solve.request.v1", "goal":"frontier",
        "limits":{"max_states":10,"max_transitions":10,"max_dominance_checks":1,"use_lagrangian":false},
        "caps":{"wire":10,"latency":10,"resident":[10],"placement":null},
        "placement":{"fixed":[0],"charge_activation":true,"non_step_peak":null},
        "blocks":[[option("A",0),option("B",1)]],
        "edges":[{"phase":0,"left":{"stock":0},"right":{"block":0},"ticks":[[0,0,0]],"multiplicity":1}],
        "families":[],"prices":[],"fixed_ids":[],"fixed":[0,0],"weights":[[1,1]],
        "checkpoints":[[[],[0]]],"tuple_extensions":0,"baseline":null
    })
}

fn response(req: &Value) -> Value {
    let out = run(serde_json::to_vec(req).unwrap().as_slice());
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn indexed_assignments_preserve_the_lexical_witness_and_reject_ambiguous_tables() {
    let mut legacy = request();
    legacy["blocks"][0][0] = legacy["blocks"][0][1].clone();
    legacy["blocks"][0][0]["assignment"] = json!([["layer", "Z"]]);
    let mut req = legacy.clone();
    req["schema"] = json!("prismaquant.pact_solve.request.v2");
    req["assignment_table"] = json!({"members":[["layer"]], "formats":["B", "Z"]});
    req["blocks"][0][0]["assignment"] = json!([1]);
    req["blocks"][0][1]["assignment"] = json!([0]);
    let expected = response(&legacy);
    assert_eq!(expected["points"][0]["choices"], json!([1]));
    assert_eq!(response(&req), expected);
    for (key, invalid) in [
        ("/schema", legacy["schema"].clone()),
        ("/assignment_table", Value::Null),
        ("/assignment_table", json!([[["layer"]], ["B", "Z"]])),
        ("/assignment_table/members", json!([])),
        ("/assignment_table/members", json!([[""]])),
        ("/assignment_table/formats", json!(["Z", "B"])),
        ("/assignment_table/formats", json!(["B", "B"])),
        ("/blocks/0/0/assignment", json!([2])),
        ("/blocks/0/0/assignment", json!([0])),
        ("/blocks/0/0/assignment", json!([1, 0])),
        ("/blocks/0/0/assignment", json!([["layer", "Z"]])),
    ] {
        let mut bad = req.clone();
        *bad.pointer_mut(key).unwrap() = invalid;
        let out = run(serde_json::to_vec(&bad).unwrap().as_slice());
        assert_eq!(out.status.code(), Some(2), "accepted {key}");
        assert!(out.stdout.is_empty());
        let error: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(error["code"], "invalid_request");
    }
}

#[test]
fn first_row_has_no_dominance_predecessor() {
    let doc = response(&request());
    assert_eq!(doc["status"], "complete");
    assert_eq!(doc["counters"]["dominance_checks"], 1);
    assert_eq!(doc["points"][0]["choices"], json!([0]));
    assert_eq!(doc["points"].as_array().unwrap().len(), 1);
}

#[test]
fn transition_limit_counts_attempted_options() {
    let mut req = request();
    for spent in [0, 10] {
        req["tuple_extensions"] = json!(spent);
        req["limits"]["max_transitions"] = json!(spent + 1);
        let doc = response(&req);
        assert_eq!(doc["status"], "search_limit");
        assert_eq!(doc["points"], json!([]));
        assert_eq!(doc["counters"]["transitions"], 1);
        assert_eq!(doc["first_refusal"], "max_transitions at block 0");
    }
}

#[test]
fn one_option_uses_one_transition_with_two_active_phases() {
    let mut req = request();
    req["limits"]["max_transitions"] = json!(1);
    req["weights"] = json!([[1, 1], [1, 1]]);
    req["checkpoints"] = json!([[[], [0, 0]]]);
    let menu = req["blocks"][0].as_array_mut().unwrap();
    menu.truncate(1);
    let option = &mut menu[0];
    option["entry"] = json!([0, 0]);
    option["exit"] = json!([0, 0]);
    option["phases"] = json!([1, 2]);
    req["edges"][0]["ticks"] = json!([[0, 0, 3]]);
    for (edges, ticks) in [(req["edges"].clone(), 4), (json!([]), 1)] {
        req["edges"] = edges;
        let doc = response(&req);
        assert_eq!(doc["status"], "complete");
        assert_eq!(doc["points"][0]["choices"], json!([0]));
        assert_eq!(doc["points"][0]["phases"], json!([ticks, 2]));
        assert_eq!(doc["counters"]["transitions"], 1);
    }
}

#[test]
fn folding_caps_the_total_cells_before_allocating_the_next_table() {
    let mut req = request();
    let menus = ["left", "right"].map(|name| {
        (0..1024)
            .map(|i| {
                let mut option = req["blocks"][0][0].clone();
                option["assignment"] = json!([[name, i.to_string()]]);
                option["exit"] = json!([i]);
                option
            })
            .collect::<Vec<_>>()
    });
    req["blocks"] = json!(menus);
    req["edges"][0]["left"] = json!({"block": 0});
    req["edges"][0]["right"] = json!({"block": 1});
    req["edges"][0]["ticks"] = json!((0..1024).map(|i| [i, 0, 0]).collect::<Vec<_>>());
    req["limits"]["max_transitions"] = json!(1);
    let doc = response(&req);
    assert_eq!(doc["status"], "search_limit");
    assert_eq!(doc["points"], json!([]));
    assert_eq!(doc["counters"]["transitions"], 0);
    assert_eq!(
        doc["first_refusal"],
        "folding tables exceed 1048576 cells at block 1"
    );
}

#[test]
fn goal_must_be_a_string() {
    let mut req = request();
    req["goal"] = json!({"frontier": null});
    let out = run(serde_json::to_vec(&req).unwrap().as_slice());
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    let error: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(error["code"], "invalid_request");
}

#[test]
fn oversized_frame_returns_a_structured_error() {
    let out = run(io::repeat(b' ').take(256 * 1024 * 1024 + 1));
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    let error: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(error["schema"], "prismaquant.pact_solve.error.v1");
    assert_eq!(error["code"], "request_too_large");
}

#[test]
fn named_objects_reject_positional_arrays() {
    let shapes = [
        (
            "",
            "schema goal limits caps placement blocks edges families prices fixed_ids fixed weights checkpoints tuple_extensions baseline",
        ),
        (
            "/limits",
            "max_states max_transitions max_dominance_checks use_lagrangian",
        ),
        ("/caps", "wire latency resident placement"),
        ("/placement", "fixed charge_activation non_step_peak"),
        (
            "/blocks/0/0",
            "assignment amounts phases peaks needs entry exit",
        ),
        ("/edges/0", "phase left right ticks multiplicity"),
        ("/edges/0/left", "stock"),
    ];
    for (pointer, keys) in shapes {
        let mut req = request();
        let slot = req.pointer_mut(pointer).unwrap();
        *slot = Value::Array(
            keys.split_whitespace()
                .map(|key| slot[key].clone())
                .collect(),
        );
        let out = run(serde_json::to_vec(&req).unwrap().as_slice());
        assert_eq!(
            out.status.code(),
            Some(2),
            "accepted positional object at {pointer:?}"
        );
        assert!(out.stdout.is_empty());
    }
}
