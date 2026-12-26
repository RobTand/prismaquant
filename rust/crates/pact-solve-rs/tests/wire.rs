#![forbid(unsafe_code)]
use serde_json::{Value, json};
use std::io::{self, Read};
use std::process::{Command, Output, Stdio};

fn run(input: impl Read) -> Output {
    run_env(input, None)
}

fn run_env(mut input: impl Read, threads: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_pact-solve-rs"));
    command
        .env_remove("PACT_SOLVE_THREADS")
        .env_remove("RAYON_NUM_THREADS");
    if let Some(n) = threads {
        command.env("PACT_SOLVE_THREADS", n);
    }
    let mut child = command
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

const CASE_KEYS: [&str; 4] = ["goal", "limits", "caps", "baseline"];

// Move the inline case of a v1 request into a batch of the given cases.
fn batch(single: &Value, cases: &[Value]) -> Value {
    let mut req = single.clone();
    let plan = req.as_object_mut().unwrap();
    for key in CASE_KEYS {
        plan.remove(key);
    }
    plan.insert(
        "schema".into(),
        json!("prismaquant.pact_solve.batch_request.v1"),
    );
    plan.insert("cases".into(), json!(cases));
    req
}

fn inline(single: &Value, case: &Value) -> Value {
    let mut req = single.clone();
    for key in CASE_KEYS {
        req[key] = case[key].clone();
    }
    req
}

// A batch reply is the single reply plus the index of the case that it solves.
fn indexed(replies: &[Value]) -> Value {
    replies
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut r = r.clone();
            r["case_index"] = json!(i);
            r
        })
        .collect()
}

fn heterogeneous_cases(single: &Value) -> Vec<Value> {
    let base: Value = CASE_KEYS
        .iter()
        .map(|&k| (k.to_string(), single[k].clone()))
        .collect();
    let with = |pointer: &str, value: Value| {
        let mut case = base.clone();
        *case.pointer_mut(pointer).unwrap() = value;
        case
    };
    vec![
        base.clone(),
        with("/goal", json!("optimum")),
        with("/baseline", json!([1])),
        with("/caps/latency", json!(-1)),
        with("/limits/max_transitions", json!(1)),
        with("/limits/max_states", json!(1)),
        with("/caps/resident", json!([0])),
        with("/limits/use_lagrangian", json!(true)),
    ]
}

#[test]
fn batch_replies_equal_single_replies_for_any_thread_count() {
    let mut single = request();
    single["blocks"][0].as_array_mut().unwrap().push(json!({
        "assignment":[["layer","C"]], "amounts":[-1,3,0], "phases":[0], "peaks":[0,0],
        "needs":[], "entry":[0], "exit":[0]
    }));
    single["limits"]["max_dominance_checks"] = json!(100);
    let cases = heterogeneous_cases(&single);
    let expected: Vec<Value> = cases
        .iter()
        .map(|c| response(&inline(&single, c)))
        .collect();
    let statuses: Vec<_> = expected
        .iter()
        .map(|r| r["status"].as_str().unwrap())
        .collect();
    for status in ["complete", "infeasible", "search_limit"] {
        assert!(statuses.contains(&status), "{statuses:?}");
    }
    let mut outputs = Vec::new();
    for (threads, env) in [
        (Some(1), None),
        (Some(2), None),
        (Some(8), None),
        (Some(4), None),
        (Some(999_999), None),
        (None, Some("8")),
        (None, Some("999999")),
        (None, None),
    ] {
        let mut req = batch(&single, &cases);
        if let Some(n) = threads {
            req["threads"] = json!(n);
        }
        let out = run_env(serde_json::to_vec(&req).unwrap().as_slice(), env);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(doc["schema"], "prismaquant.pact_solve.batch_result.v1");
        assert_eq!(doc["results"], indexed(&expected));
        outputs.push(out.stdout);
    }
    assert!(outputs.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn batch_coverage_errors_equal_single_replies() {
    let mut single = request();
    single["families"] = json!(["fam"]);
    single["prices"] = json!([[0, 0]]);
    single["blocks"][0][1]["needs"] = json!([0]);
    let cases = heterogeneous_cases(&single);
    let expected: Vec<Value> = cases
        .iter()
        .map(|c| response(&inline(&single, c)))
        .collect();
    assert!(expected.iter().any(|r| r["status"] == "coverage_error"));
    let doc = response(&batch(&single, &cases));
    assert_eq!(doc["results"], indexed(&expected));
}

#[test]
fn batch_requests_refuse_invalid_shapes() {
    let single = request();
    let cases = heterogeneous_cases(&single);
    let good = batch(&single, &cases[..2]);
    let mut invalid = Vec::new();
    for (pointer, value) in [
        ("/cases", json!([])),
        (
            "/cases/0",
            json!(["frontier", single["limits"], single["caps"], null]),
        ),
        ("/cases/0/baseline", json!([0, 0])),
        ("/cases/0/baseline", json!([2])),
        ("/cases/0/caps/resident", json!([0, 0])),
        ("/cases/1/limits/max_transitions", json!(0)),
    ] {
        let mut req = good.clone();
        *req.pointer_mut(pointer).unwrap() = value;
        invalid.push((pointer.to_string(), req));
    }
    for (key, value) in [
        ("threads", json!(0)),
        ("threads", json!(null)),
        ("goal", json!("optimum")),
        ("extra", json!(1)),
    ] {
        let mut req = good.clone();
        req[key] = value;
        invalid.push((key.to_string(), req));
    }
    let mut extra = good.clone();
    extra["cases"][0]["threads"] = json!(1);
    invalid.push(("case field".into(), extra));
    for key in ["threads", "cases"] {
        let mut req = single.clone();
        req[key] = json!(if key == "threads" {
            json!(1)
        } else {
            json!([cases[0]])
        });
        invalid.push((format!("v1 {key}"), req));
    }
    let mut missing = single.clone();
    missing.as_object_mut().unwrap().remove("baseline");
    invalid.push(("v1 without baseline".into(), missing));
    for (name, req) in invalid {
        let out = run(serde_json::to_vec(&req).unwrap().as_slice());
        assert_eq!(out.status.code(), Some(2), "accepted {name}");
        assert!(out.stdout.is_empty());
        let error: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(error["code"], "invalid_request", "{name}");
    }
    let out = run_env(serde_json::to_vec(&good).unwrap().as_slice(), Some("0"));
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
}

#[test]
fn signed_loss_and_weighted_ticks_cross_machine_limits() {
    let mut req = request();
    let huge = i128::MAX;
    let unsigned = u64::MAX;
    req["goal"] = json!("optimum");
    req["limits"]["use_lagrangian"] = json!(true);
    req["weights"] = json!([[huge, 1]]);
    req["caps"] = json!({"wire":unsigned,"latency":u128::MAX-1,"resident":[unsigned],"placement":[u128::MAX]});
    req["placement"]["fixed"] = json!([unsigned]);
    req["blocks"][0][0]["amounts"] = json!([huge, unsigned, unsigned]);
    req["blocks"][0][0]["phases"] = json!([2]);
    req["blocks"][0][0]["peaks"] = json!([huge, 0]);
    req["blocks"][0][1]["amounts"] = json!([i128::MIN, huge, huge]);
    req["blocks"][0][1]["phases"] = json!([3]);
    let result = response(&req);
    let v = &result["points"][0];
    assert_eq!(v["choices"], json!([0]));
    assert_eq!(
        v["vector"],
        json!([
            huge,
            unsigned,
            u128::MAX - 1,
            unsigned,
            huge as u128 + 2 * unsigned as u128
        ])
    );
}
