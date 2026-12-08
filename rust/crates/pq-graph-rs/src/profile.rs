//! The serving-profile call-chain proof of `tools/bazel/build_files.py`, ported
//! rule for rule. It proves that `prismaquant/serving_profiles.py` imports only
//! the spec fields in `SPEC_FIELDS` and the modules of its legacy validator table.

use std::collections::BTreeSet;
use std::ptr::NonNull;

use ruff_python_ast::visitor::source_order::walk_node;
use ruff_python_ast::{
    AnyNodeRef as Node, BoolOp, CmpOp, Comprehension, Expr, ExprCall, ExprContext, Number, Stmt,
    StmtFunctionDef,
};
use serde_json::Value;

use crate::Map;
use crate::paths::{literal, name};
use crate::scan::{Bindings, Nodes};

/// The proof's hypothesis: (spec section, parser class, fields that name modules).
pub const SPEC_FIELDS: &[(&str, &str, &[&str])] = &[
    ("export_lane", "ExportLaneSpec", &["codec_formats_from"]),
    (
        "format_rules",
        "ServingFormatRule",
        &["allow_formats_from", "deny_formats_from"],
    ),
    ("shape_rules", "ShapeRule", &["formats_from"]),
    ("serving_lanes", "ServingLaneSpec", &["formats_from"]),
    (
        "runtime_shape_validators",
        "RuntimeShapeValidatorRule",
        &["callable", "callable_path"],
    ),
];
const TABLE: &str = "_LEGACY_RUNTIME_VALIDATORS";

#[derive(Clone, Copy, PartialEq)]
enum Owner<'a> {
    Function(&'a str),
    Method(&'a str, &'a str),
}

fn module(reference: &str) -> &str {
    reference
        .split_once(':')
        .or_else(|| reference.rsplit_once('.'))
        .map_or(reference, |(module, _)| module)
}

/// The modules a spec names in its proved fields, or None for an unknown shape.
pub fn spec_modules(payload: &Value) -> Option<Vec<&str>> {
    let payload = payload.as_object()?;
    let mut modules = Vec::new();
    for (section, _, keys) in SPEC_FIELDS {
        let Some(value) = payload.get(*section).filter(|value| !value.is_null()) else {
            continue;
        };
        let rows = if *section == "export_lane" {
            std::slice::from_ref(value)
        } else {
            value.as_array()?
        };
        for row in rows {
            let row = row.as_object()?;
            for key in *keys {
                let Some(value) = row.get(*key).filter(|value| !value.is_null()) else {
                    continue;
                };
                let refs = if *section == "runtime_shape_validators" {
                    std::slice::from_ref(value)
                } else {
                    value.as_array()?
                };
                for value in refs {
                    modules.push(module(value.as_str()?));
                }
            }
        }
    }
    Some(modules)
}

fn ensure(ok: bool) -> Option<()> {
    ok.then_some(())
}

fn ptr<'a>(node: impl Into<Node<'a>>) -> NonNull<()> {
    node.into().as_ptr()
}

fn subtree<'a>(node: impl Into<Node<'a>>) -> Vec<Node<'a>> {
    let mut nodes = Nodes::default();
    walk_node(&mut nodes, node.into());
    nodes.nodes
}

fn calls_in<'a>(node: impl Into<Node<'a>>) -> impl Iterator<Item = &'a ExprCall> {
    subtree(node).into_iter().filter_map(|node| match node {
        Node::ExprCall(call) => Some(call),
        _ => None,
    })
}

fn single<T>(mut items: impl Iterator<Item = T>) -> Option<T> {
    let first = items.next();
    items.next().is_none().then_some(first).flatten()
}

/// The one non-async `def wanted` in `body`, as `_profile_single_def` finds it.
fn function<'a>(body: &'a [Stmt], wanted: &str) -> Option<&'a StmtFunctionDef> {
    single(body.iter().filter_map(|stmt| match stmt {
        Stmt::FunctionDef(n) if !n.is_async && n.name.as_str() == wanted => Some(n),
        _ => None,
    }))
}

fn method<'a>(body: &'a [Stmt], class: &str, wanted: &str) -> Option<&'a StmtFunctionDef> {
    let class = single(body.iter().filter_map(|stmt| match stmt {
        Stmt::ClassDef(n) if n.name.as_str() == class => Some(n),
        _ => None,
    }))?;
    function(&class.body, wanted)
}

/// A positional-or-keyword parameter, as `fn.args.args[index].arg` names it.
fn param(function: &StmtFunctionDef, index: usize) -> Option<&str> {
    function
        .parameters
        .args
        .get(index)
        .map(|arg| arg.parameter.name.as_str())
}

fn keyword<'a>(call: &'a ExprCall, wanted: &str) -> Option<&'a Expr> {
    call.arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().is_some_and(|arg| arg.as_str() == wanted))
        .map(|kw| &kw.value)
}

/// `function(arg)` gives `arg`; any other expression stays as it is.
fn unwrap<'a>(expr: &'a Expr, function: &str) -> &'a Expr {
    match expr {
        Expr::Call(call)
            if name(&call.func) == Some(function)
                && call.arguments.keywords.is_empty()
                && call.arguments.args.len() == 1 =>
        {
            &call.arguments.args[0]
        }
        _ => expr,
    }
}

fn self_attr(expr: &Expr, attr: &str) -> bool {
    matches!(expr, Expr::Attribute(n) if n.attr.as_str() == attr && name(&n.value) == Some("self"))
}

fn empty_default(expr: &Expr) -> bool {
    match expr {
        Expr::Tuple(n) => n.elts.is_empty(),
        Expr::List(n) => n.elts.is_empty(),
        Expr::Dict(n) => n.items.is_empty(),
        Expr::NoneLiteral(_) => true,
        _ => literal(expr) == Some(""),
    }
}

/// The literal key of `payload.get('k'[, <empty>])` or `payload['k']`.
fn payload_key<'a>(expr: &'a Expr, payload: &str) -> Option<&'a str> {
    match expr {
        Expr::Call(call) if call.arguments.keywords.is_empty() => {
            let Expr::Attribute(get) = &*call.func else {
                return None;
            };
            let args = &call.arguments.args;
            let shape = args.len() == 1 || args.len() == 2 && empty_default(&args[1]);
            (get.attr.as_str() == "get" && name(&get.value) == Some(payload) && shape)
                .then(|| literal(&args[0]))
                .flatten()
        }
        Expr::Subscript(n) if n.ctx == ExprContext::Load && name(&n.value) == Some(payload) => {
            literal(&n.slice)
        }
        _ => None,
    }
}

fn field_key(expr: &Expr, payload: &str, class: &str) -> bool {
    let fields = SPEC_FIELDS.iter().find(|(_, cls, _)| *cls == class);
    payload_key(expr, payload).is_some_and(|key| fields.is_some_and(|row| row.2.contains(&key)))
}

/// The iterables of loops and comprehensions in `root` that enclose `call` and bind `var`.
fn enclosing_iters<'a>(root: &'a StmtFunctionDef, call: &ExprCall, var: &str) -> Vec<&'a Expr> {
    let mut iters = Vec::new();
    for node in subtree(root) {
        let generators: &[Comprehension] = match node {
            Node::StmtFor(n) if !n.is_async => &[],
            Node::ExprGenerator(n) => &n.generators,
            Node::ExprListComp(n) => &n.generators,
            Node::ExprSetComp(n) => &n.generators,
            Node::ExprDictComp(n) => &n.generators,
            _ => continue,
        };
        let mut items: Vec<_> = generators
            .iter()
            .map(|item| (&item.target, &item.iter))
            .collect();
        if let Node::StmtFor(n) = node {
            items.push((&*n.target, &*n.iter));
        }
        if subtree(node).iter().any(|inner| inner.ptr_eq(call.into())) {
            iters.extend(
                items
                    .into_iter()
                    .filter(|(target, _)| name(target) == Some(var))
                    .map(|(_, iter)| iter),
            );
        }
    }
    iters
}

fn separator(expr: &Expr, text: &str) -> bool {
    let Expr::StringLiteral(n) = expr else {
        return false;
    };
    n.value.to_str() == text && !n.value.is_unicode()
}

/// Python compares `ast.unparse(value)` with `{param}.split(':', 1)` or `{param}.rsplit('.', 1)`.
fn split(expr: &Expr, param: &str, method: &str, text: &str) -> bool {
    let Expr::Call(call) = expr else {
        return false;
    };
    let (Expr::Attribute(attr), [sep, Expr::NumberLiteral(count)]) =
        (&*call.func, &*call.arguments.args)
    else {
        return false;
    };
    attr.attr.as_str() == method
        && name(&attr.value) == Some(param)
        && call.arguments.keywords.is_empty()
        && separator(sep, text)
        && matches!(&count.value, Number::Int(one) if *one == 1u8)
}

fn module_split(branch: &[Stmt], allowed: impl Fn(&Expr) -> bool) -> bool {
    let [Stmt::Assign(assign)] = branch else {
        return false;
    };
    let [Expr::Tuple(target)] = &*assign.targets else {
        return false;
    };
    let [first, second] = &*target.elts else {
        return false;
    };
    name(first) == Some("module_name")
        && name(second).is_some_and(|attr| attr != "module_name")
        && allowed(&assign.value)
}

/// The split and the import at the start of a profile loader (`profile_loader_call`).
fn loader_call(function: &StmtFunctionDef) -> Option<&ExprCall> {
    let docstring =
        matches!(function.body.first(), Some(Stmt::Expr(n)) if n.value.is_string_literal_expr());
    let operand = param(function, 0)?;
    let [first, load, ..] = &function.body[usize::from(docstring)..] else {
        return None;
    };
    let colon = |value: &Expr| split(value, operand, "split", ":");
    let dot = |value: &Expr| split(value, operand, "rsplit", ".");
    ensure(match first {
        Stmt::If(n) => {
            matches!(&*n.test, Expr::Compare(test) if separator(&test.left, ":")
                && *test.ops == [CmpOp::In]
                && matches!(&*test.comparators, [name_expr] if name(name_expr) == Some(operand)))
                && module_split(&n.body, colon)
                && matches!(&*n.elif_else_clauses, [clause] if clause.test.is_none()
                    && module_split(&clause.body, dot))
        }
        _ => module_split(std::slice::from_ref(first), |value| {
            colon(value) || dot(value)
        }),
    })?;
    let load = match load {
        Stmt::Try(n) if !n.is_star => n.body.first()?,
        _ => load,
    };
    let value = match load {
        Stmt::Assign(n) => Some(&n.value),
        Stmt::Return(n) => n.value.as_ref(),
        _ => None,
    };
    let mut call = value?.as_call_expr()?;
    if name(&call.func) == Some("getattr")
        && call.arguments.keywords.is_empty()
        && let [inner, Expr::Name(_)] = &*call.arguments.args
    {
        call = inner.as_call_expr()?;
    }
    let [arg] = &*call.arguments.args else {
        return None;
    };
    (call.arguments.keywords.is_empty() && name(arg) == Some("module_name")).then_some(call)
}

fn imports_ok(all: &[Node<'_>]) -> bool {
    all.iter().all(|node| match node {
        Node::StmtImport(n) => !n.names.iter().any(|alias| {
            let root = alias.name.as_str().split('.').next().unwrap_or("");
            matches!(root, "importlib" | "pkgutil" | "runpy" | "builtins")
        }),
        Node::StmtImportFrom(n) => {
            let module = n.module.as_ref().map_or("", |module| module.as_str());
            match module.split('.').next().unwrap_or("") {
                "pkgutil" | "runpy" | "builtins" => false,
                "importlib" => n.names.iter().all(|alias| {
                    matches!(
                        (module, alias.name.as_str()),
                        ("importlib", "import_module") | ("importlib.resources", "as_file")
                    )
                }),
                _ => true,
            }
        }
        _ => true,
    })
}

/// Every node in `nodes` that binds or declares `target` (`_profile_binding_sites`).
fn binding_sites<'a>(nodes: &[Node<'a>], target: &str) -> Vec<Node<'a>> {
    nodes
        .iter()
        .copied()
        .filter(|node| match node {
            Node::ExprName(n) => n.id.as_str() == target && n.ctx != ExprContext::Load,
            Node::StmtFunctionDef(n) => n.name.as_str() == target,
            Node::StmtClassDef(n) => n.name.as_str() == target,
            Node::ExceptHandlerExceptHandler(n) => n.name.as_deref() == Some(target),
            Node::PatternMatchAs(n) => n.name.as_deref() == Some(target),
            Node::PatternMatchStar(n) => n.name.as_deref() == Some(target),
            Node::PatternMatchMapping(n) => n.rest.as_deref() == Some(target),
            Node::Parameter(n) => n.name.as_str() == target,
            Node::TypeParamTypeVar(n) => n.name.as_str() == target,
            Node::TypeParamTypeVarTuple(n) => n.name.as_str() == target,
            Node::TypeParamParamSpec(n) => n.name.as_str() == target,
            Node::StmtGlobal(n) => n.names.iter().any(|id| id.as_str() == target),
            Node::StmtNonlocal(n) => n.names.iter().any(|id| id.as_str() == target),
            Node::Alias(n) => {
                n.name.as_str() == "*"
                    || n.asname
                        .as_deref()
                        .unwrap_or_else(|| n.name.as_str().split('.').next().unwrap_or(""))
                        == target
            }
            _ => false,
        })
        .collect()
}

/// `_serving_profile_call_chain_ok`: in-module wrappers and spec parsers read only `SPEC_FIELDS`.
fn call_chain_ok(
    body: &[Stmt],
    all: &[Node<'_>],
    calls: &[&ExprCall],
    loaders: &[&StmtFunctionDef],
) -> Option<()> {
    ensure(imports_ok(all))?;
    let formats = function(body, "_declared_formats")?;
    let exporter = function(body, "_declared_exporter_formats")?;
    let accepts = function(body, "_runtime_shape_validator_accepts")?;
    let mut methods: Map<(&str, &str), &StmtFunctionDef> = Map::default();
    let named = [
        ("ServingProfile", "_from_spec"),
        ("ExportLaneSpec", "emittable_formats"),
        ("RuntimeShapeValidatorRule", "check"),
    ];
    for key in named
        .into_iter()
        .chain(SPEC_FIELDS.iter().map(|row| (row.1, "from_dict")))
    {
        methods.insert(key, method(body, key.0, key.1)?);
    }

    // Every reference to a loader or wrapper is the function of a direct call.
    let direct: BTreeSet<_> = calls
        .iter()
        .filter(|call| call.func.is_name_expr())
        .map(|call| ptr(&*call.func))
        .collect();
    for node in all {
        if let Node::ExprName(n) = node
            && [
                "_declared_format_source",
                "_load_runtime_validator",
                "_declared_formats",
                "_declared_exporter_formats",
                "_runtime_shape_validator_accepts",
            ]
            .contains(&n.id.as_str())
        {
            ensure(direct.contains(&ptr(*n)))?;
        }
    }

    let mut owner = Map::default();
    for def in loaders.iter().copied().chain([formats, exporter, accepts]) {
        owner.extend(calls_in(def).map(|call| (ptr(call), Owner::Function(def.name.as_str()))));
    }
    for (&(class, def_name), &def) in &methods {
        owner.extend(calls_in(def).map(|call| (ptr(call), Owner::Method(class, def_name))));
    }

    for &call in calls {
        let who = owner.get(&ptr(call)).copied();
        let args = &call.arguments.args;
        match &*call.func {
            Expr::Name(callee) => match callee.id.as_str() {
                "_declared_format_source" => {
                    if who == Some(Owner::Function("_declared_formats"))
                        && let Some(sources) = param(formats, 1)
                        && let Some(arg) = args.first()
                    {
                        let iters = name(unwrap(arg, "str"))
                            .map(|var| enclosing_iters(formats, call, var))
                            .unwrap_or_default();
                        ensure(
                            !iters.is_empty()
                                && iters.iter().all(|iter| name(iter) == Some(sources)),
                        )?;
                    } else if who == Some(Owner::Function("_declared_exporter_formats"))
                        && let Some(path) = param(exporter, 0)
                        && let Some(arg) = args.first()
                    {
                        ensure(name(arg) == Some(path))?;
                    } else {
                        return None;
                    }
                }
                "_load_runtime_validator" => {
                    ensure(
                        who == Some(Owner::Function("_runtime_shape_validator_accepts"))
                            && args.len() == 1,
                    )?;
                    ensure(call.arguments.keywords.is_empty())?;
                    let var = name(&args[0])?;
                    let fn_nodes = subtree(accepts);
                    let assigns = accepts.body.iter().filter_map(|stmt| {
                        let Stmt::Assign(n) = stmt else {
                            return None;
                        };
                        let [Expr::Name(target)] = &*n.targets else {
                            return None;
                        };
                        (target.id.as_str() == var).then_some((target, &*n.value))
                    });
                    let (target, value) = single(assigns)?;
                    let callable_param = single(
                        accepts
                            .parameters
                            .args
                            .iter()
                            .chain(&accepts.parameters.kwonlyargs)
                            .map(|arg| &arg.parameter)
                            .filter(|param| param.name.as_str() == "callable_path"),
                    )?;
                    ensure(matches!(
                        binding_sites(&fn_nodes, var).as_slice(),
                        [site] if site.ptr_eq(target.into())
                    ))?;
                    ensure(matches!(
                        binding_sites(&fn_nodes, "callable_path").as_slice(),
                        [site] if site.ptr_eq(callable_param.into())
                    ))?;
                    let Expr::BoolOp(value) = value else {
                        return None;
                    };
                    ensure(value.op == BoolOp::Or)?;
                    let [path, Expr::Call(get)] = &*value.values else {
                        return None;
                    };
                    ensure(
                        name(path) == Some("callable_path") && get.arguments.keywords.is_empty(),
                    )?;
                    ensure(matches!(&*get.arguments.args, [Expr::Name(_)]))?;
                    let Expr::Attribute(table) = &*get.func else {
                        return None;
                    };
                    ensure(table.attr.as_str() == "get" && name(&table.value) == Some(TABLE))?;
                }
                "_declared_exporter_formats" => {
                    ensure(who == Some(Owner::Method("ExportLaneSpec", "emittable_formats")))?;
                    let var = name(args.first()?)?;
                    let iters = enclosing_iters(
                        methods[&("ExportLaneSpec", "emittable_formats")],
                        call,
                        var,
                    );
                    ensure(
                        !iters.is_empty()
                            && iters
                                .iter()
                                .all(|iter| self_attr(iter, "codec_formats_from")),
                    )?;
                }
                "_runtime_shape_validator_accepts" => {
                    ensure(
                        who == Some(Owner::Method("RuntimeShapeValidatorRule", "check"))
                            && args.len() <= 2,
                    )?;
                    let keywords = &call.arguments.keywords;
                    ensure(keywords.iter().all(|kw| kw.arg.is_some()))?;
                    // Python keeps the last value of a repeated keyword.
                    let path = keywords.iter().rev().find(|kw| {
                        kw.arg
                            .as_ref()
                            .is_some_and(|arg| arg.as_str() == "callable_path")
                    })?;
                    ensure(self_attr(&path.value, "callable_path"))?;
                }
                "_declared_formats" => {
                    let Some(Owner::Method(class, "from_dict")) = who else {
                        return None;
                    };
                    ensure(matches!(
                        class,
                        "ServingFormatRule" | "ShapeRule" | "ServingLaneSpec"
                    ))?;
                    let payload = param(methods[&(class, "from_dict")], 1)?;
                    let sources = args.get(1).or_else(|| keyword(call, "sources"))?;
                    ensure(field_key(sources, payload, class))?;
                }
                "ExportLaneSpec" | "RuntimeShapeValidatorRule" => return None,
                _ => {}
            },
            Expr::Attribute(attr) if attr.attr.as_str() == "from_dict" => {
                let Some(&(section, _, _)) = name(&attr.value)
                    .and_then(|class| SPEC_FIELDS.iter().find(|row| row.1 == class))
                else {
                    continue;
                };
                ensure(
                    who == Some(Owner::Method("ServingProfile", "_from_spec")) && args.len() == 1,
                )?;
                ensure(call.arguments.keywords.is_empty())?;
                let from_spec = methods[&("ServingProfile", "_from_spec")];
                let payload = param(from_spec, 1)?;
                if section == "export_lane" {
                    ensure(payload_key(&args[0], payload) == Some(section))?;
                } else {
                    let iters = enclosing_iters(from_spec, call, name(&args[0])?);
                    ensure(
                        !iters.is_empty()
                            && iters
                                .iter()
                                .all(|iter| payload_key(iter, payload) == Some(section)),
                    )?;
                }
            }
            _ => {}
        }
    }

    for node in all {
        if let Node::ExprAttribute(n) = node
            && matches!(n.attr.as_str(), "codec_formats_from" | "callable_path")
        {
            ensure(n.ctx == ExprContext::Load)?;
        }
    }

    // ExportLaneSpec.from_dict and RuntimeShapeValidatorRule.from_dict extract only proved fields.
    for (class, field) in [
        ("ExportLaneSpec", "codec_formats_from"),
        ("RuntimeShapeValidatorRule", "callable_path"),
    ] {
        let from_dict = methods[&(class, "from_dict")];
        let payload = param(from_dict, 1)?;
        let cls = param(from_dict, 0)?;
        let built = single(calls_in(from_dict).filter(|call| name(&call.func) == Some(cls)))?;
        let value = keyword(built, field)?;
        if class == "ExportLaneSpec" {
            let Expr::Call(tuple) = value else {
                return None;
            };
            ensure(name(&tuple.func) == Some("tuple") && tuple.arguments.keywords.is_empty())?;
            let [Expr::Generator(generator)] = &*tuple.arguments.args else {
                return None;
            };
            let [item] = &*generator.generators else {
                return None;
            };
            let var = name(&item.target)?;
            ensure(item.ifs.is_empty() && field_key(&item.iter, payload, class))?;
            ensure(name(unwrap(&generator.elt, "str")) == Some(var))?;
        } else {
            let value = unwrap(value, "_optional_str");
            let items = match value {
                Expr::BoolOp(n) if n.op == BoolOp::Or => &n.values[..],
                _ => std::slice::from_ref(value),
            };
            ensure(items.iter().all(|item| field_key(item, payload, class)))?;
        }
    }
    Some(())
}

/// `serving_profile_modules`: the modules the legacy validator table names, if the
/// two profile loaders explain every computed import (`unnamed`).
pub fn modules(
    body: &[Stmt],
    all: &[Node<'_>],
    calls: &[&ExprCall],
    unnamed: &[&Expr],
    bindings: &Bindings<'_>,
) -> Option<Vec<String>> {
    let loaders: Vec<_> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::FunctionDef(n)
                if !n.is_async
                    && matches!(
                        n.name.as_str(),
                        "_declared_format_source" | "_load_runtime_validator"
                    ) =>
            {
                Some(n)
            }
            _ => None,
        })
        .collect();
    ensure(loaders.len() == 2 && loaders[0].name != loaders[1].name)?;
    let imports = loaders
        .iter()
        .map(|&def| loader_call(def))
        .collect::<Option<Vec<_>>>()?;
    let operands: BTreeSet<_> = imports
        .iter()
        .map(|call| ptr(&call.arguments.args[0]))
        .collect();
    ensure(
        operands
            == unnamed
                .iter()
                .map(|&expr| ptr(expr))
                .collect::<BTreeSet<_>>(),
    )?;
    for &call in calls {
        let meanings = bindings.meanings(&call.func);
        if imports.iter().any(|&import| std::ptr::eq(import, call)) {
            ensure(meanings == ["importlib.import_module"])?;
        } else {
            ensure(!meanings.iter().any(|meaning| {
                matches!(
                    meaning.as_str(),
                    "importlib.import_module" | "__import__" | "builtins.__import__"
                )
            }))?;
        }
    }
    call_chain_ok(body, all, calls, &loaders)?;

    ensure(
        binding_sites(all, TABLE)
            .iter()
            .all(|site| matches!(site, Node::ExprName(_))),
    )?;
    let mut uses: BTreeSet<_> = all
        .iter()
        .filter(|node| matches!(node, Node::ExprName(n) if n.id.as_str() == TABLE))
        .map(|node| node.as_ptr())
        .collect();
    for &call in calls {
        if let Expr::Attribute(attr) = &*call.func
            && attr.attr.as_str() == "get"
            && let Expr::Name(value) = &*attr.value
        {
            uses.remove(&ptr(value));
        }
    }
    let (mut modules, mut defs) = (BTreeSet::new(), 0);
    for stmt in body {
        let (target, value) = match stmt {
            Stmt::Assign(n) if n.targets.len() == 1 => (&n.targets[0], Some(&*n.value)),
            Stmt::AnnAssign(n) => (&*n.target, n.value.as_deref()),
            _ => continue,
        };
        let Expr::Name(target) = target else {
            continue;
        };
        if target.id.as_str() != TABLE {
            continue;
        }
        defs += 1;
        let Some(Expr::Dict(table)) = value.filter(|_| defs == 1) else {
            return None;
        };
        uses.remove(&ptr(target));
        for item in &table.items {
            literal(item.key.as_ref()?)?;
            modules.insert(module(literal(&item.value)?).to_owned());
        }
    }
    (uses.is_empty() && defs == 1).then(|| modules.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use crate::scan::scan;

    const PROFILE_LOADER: &str = r#"from importlib import import_module
from pathlib import Path
specs = list((Path(__file__).parent / "serving_profile_specs").glob("*.json"))
_LEGACY_RUNTIME_VALIDATORS = {"old": "pkg.legacy.check"}

class ServingFormatRule:
    @classmethod
    def from_dict(cls, payload):
        return (_declared_formats((), payload.get("allow_formats_from", ())),
                _declared_formats((), payload.get("deny_formats_from", ())))

class ShapeRule:
    @classmethod
    def from_dict(cls, payload):
        return _declared_formats((), payload.get("formats_from", ()))

class RuntimeShapeValidatorRule:
    @classmethod
    def from_dict(cls, payload):
        return cls(callable_path=(payload.get("callable") or payload.get("callable_path")))
    def check(self):
        return _runtime_shape_validator_accepts(self.id, callable_path=self.callable_path)

class ExportLaneSpec:
    @classmethod
    def from_dict(cls, payload):
        return cls(codec_formats_from=tuple(str(v) for v in payload.get("codec_formats_from", ())))
    def emittable_formats(self):
        return [x for path in self.codec_formats_from for x in _declared_exporter_formats(path, self.id)]

class ServingLaneSpec:
    @classmethod
    def from_dict(cls, payload):
        return _declared_formats((), payload.get("formats_from", ()))

class ServingProfile:
    @classmethod
    def _from_spec(cls, payload):
        return (tuple(ServingFormatRule.from_dict(e) for e in payload.get("format_rules", ())),
                tuple(ShapeRule.from_dict(e) for e in payload.get("shape_rules", ())),
                tuple(RuntimeShapeValidatorRule.from_dict(e) for e in payload.get("runtime_shape_validators", ())),
                tuple(ServingLaneSpec.from_dict(e) for e in payload.get("serving_lanes", ())),
                ExportLaneSpec.from_dict(payload["export_lane"]) if payload.get("export_lane") else None)

def _declared_format_source(path):
    if ":" in path:
        module_name, attr = path.split(":", 1)
    else:
        module_name, attr = path.rsplit(".", 1)
    return getattr(import_module(module_name), attr)

def _declared_formats(literal, sources):
    return [x for source in sources for x in _declared_format_source(str(source))]

def _declared_exporter_formats(path, lane_id):
    return _declared_format_source(path)

def _runtime_shape_validator_accepts(validator_id, *, callable_path=None):
    path = callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)
    return _load_runtime_validator(path)

def _load_runtime_validator(callable_path):
    module_name, attr = callable_path.split(":", 1)
    return getattr(import_module(module_name), attr)
"#;

    const VALIDATOR_DEF: &str =
        "def _runtime_shape_validator_accepts(validator_id, *, callable_path=None):\n";
    const VALIDATOR_ASSIGN: &str =
        "    path = callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)\n";
    const VALIDATOR_RETURN: &str = "    return _load_runtime_validator(path)\n";

    #[test]
    fn baseline_profile_loader_is_proved() {
        let facts = scan("prismaquant/serving_profiles.py", PROFILE_LOADER).unwrap();
        assert!(facts.dynamic);
        assert_eq!(
            facts.serving_profile_modules.as_deref(),
            Some(&["pkg.legacy".to_owned()][..])
        );
    }

    #[test]
    fn validator_path_rebindings_reject_call_chain_proof() {
        let cases: [(&str, String); 27] = [
            (
                "ann_assign_valued",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    path: str = \"pkg.other:f\"\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "ann_assign_bare",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    path: str\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "aug_assign",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    path += \"x\"\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "multi_target_assign",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    path = other = \"pkg.other:f\"\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "unpack_assign",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    path, _ = (\"pkg.other:f\", None)\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "named_expr",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    if (path := \"pkg.other:f\"):\n        pass\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "for_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    for path in (\"pkg.other:f\",):\n        pass\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "async_for_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    async def _loop(xs):\n        async for path in xs:\n            pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "comprehension_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    _ = [path for path in (\"pkg.other:f\",)]\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "with_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    with ctx() as path:\n        pass\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "async_with_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    async def _ctx(cm):\n        async with cm() as path:\n            pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "delete_target",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    del path\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "type_alias",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    type path = str\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "except_handler",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    try:\n        pass\n    except Exception as path:\n        pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "match_as",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    match validator_id:\n        case path:\n            pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "match_star",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    match (validator_id,):\n        case [*path]:\n            pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "match_mapping_rest",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    match {{}}:\n        case {{**path}}:\n            pass\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "function_def",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    def path():\n        return \"pkg.other:f\"\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "async_function_def",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!(
                        "    async def path():\n        return \"pkg.other:f\"\n{VALIDATOR_RETURN}"
                    ),
                    1,
                ),
            ),
            (
                "class_def",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    class path:\n        pass\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "import_alias",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    import other as path\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "import_root",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    import path.sub\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "import_from_alias",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    from .other import VALUE as path\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
            (
                "parameter",
                PROFILE_LOADER.replacen(
                    VALIDATOR_DEF,
                    "def _runtime_shape_validator_accepts(validator_id, path=None, *, callable_path=None):\n",
                    1,
                ),
            ),
            (
                "type_param",
                PROFILE_LOADER.replacen(
                    VALIDATOR_DEF,
                    "def _runtime_shape_validator_accepts[path](validator_id, *, callable_path=None):\n",
                    1,
                ),
            ),
            (
                "global_decl",
                PROFILE_LOADER.replacen(
                    VALIDATOR_ASSIGN,
                    &format!("    global path\n{VALIDATOR_ASSIGN}"),
                    1,
                ),
            ),
            (
                "nonlocal_decl",
                PROFILE_LOADER.replacen(
                    VALIDATOR_RETURN,
                    &format!("    def _rebind():\n        nonlocal path\n{VALIDATOR_RETURN}"),
                    1,
                ),
            ),
        ];
        for (label, source) in cases {
            assert_ne!(source, PROFILE_LOADER, "{label}: fixture did not mutate");
            let facts = scan("prismaquant/serving_profiles.py", &source)
                .unwrap_or_else(|| panic!("{label}: failed to parse"));
            assert!(facts.dynamic, "{label}: lost dynamic import");
            assert!(
                facts.serving_profile_modules.is_none(),
                "{label}: call-chain proof unexpectedly succeeded"
            );
        }
    }

    #[test]
    fn table_non_name_rebindings_reject_call_chain_proof() {
        let cases = [
            (
                "import_from_alias",
                "from .other import TABLE as _LEGACY_RUNTIME_VALIDATORS\n",
            ),
            (
                "import_from_direct",
                "from .other import _LEGACY_RUNTIME_VALIDATORS\n",
            ),
            (
                "import_alias",
                "import other as _LEGACY_RUNTIME_VALIDATORS\n",
            ),
            ("import_root", "import _LEGACY_RUNTIME_VALIDATORS.sub\n"),
            ("import_from_star", "from .other import *\n"),
            (
                "function_def",
                "def _LEGACY_RUNTIME_VALIDATORS():\n    return {}\n",
            ),
            (
                "async_function_def",
                "async def _LEGACY_RUNTIME_VALIDATORS():\n    return {}\n",
            ),
            ("class_def", "class _LEGACY_RUNTIME_VALIDATORS:\n    pass\n"),
            (
                "except_handler",
                "try:\n    pass\nexcept Exception as _LEGACY_RUNTIME_VALIDATORS:\n    pass\n",
            ),
            (
                "parameter",
                "def _shadow(_LEGACY_RUNTIME_VALIDATORS):\n    return _LEGACY_RUNTIME_VALIDATORS.get(\"old\")\n",
            ),
            (
                "match_as",
                "match 1:\n    case _LEGACY_RUNTIME_VALIDATORS:\n        pass\n",
            ),
            (
                "match_star",
                "match [1]:\n    case [*_LEGACY_RUNTIME_VALIDATORS]:\n        pass\n",
            ),
            (
                "match_mapping_rest",
                "match {}:\n    case {**_LEGACY_RUNTIME_VALIDATORS}:\n        pass\n",
            ),
            ("type_alias", "type _LEGACY_RUNTIME_VALIDATORS = dict\n"),
            (
                "type_var",
                "def _typed[_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n",
            ),
            (
                "type_var_tuple",
                "def _typed[*_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n",
            ),
            (
                "param_spec",
                "def _typed[**_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n",
            ),
            (
                "global_decl",
                "def _mut():\n    global _LEGACY_RUNTIME_VALIDATORS\n",
            ),
        ];
        for (label, suffix) in cases {
            let source = format!("{PROFILE_LOADER}{suffix}");
            let facts = scan("prismaquant/serving_profiles.py", &source)
                .unwrap_or_else(|| panic!("{label}: failed to parse"));
            assert!(facts.dynamic, "{label}: lost dynamic import");
            assert!(
                facts.serving_profile_modules.is_none(),
                "{label}: call-chain proof unexpectedly succeeded"
            );
        }
    }

    #[test]
    fn positional_or_keyword_callable_path_is_proved() {
        let source = PROFILE_LOADER.replacen(
            VALIDATOR_DEF,
            "def _runtime_shape_validator_accepts(validator_id, callable_path=None):\n",
            1,
        );
        assert_ne!(source, PROFILE_LOADER);
        let facts = scan("prismaquant/serving_profiles.py", &source).unwrap();
        assert!(facts.dynamic);
        assert_eq!(
            facts.serving_profile_modules.as_deref(),
            Some(&["pkg.legacy".to_owned()][..])
        );
    }

    #[test]
    fn validator_scope_callable_path_and_table_get_bypasses_reject_proof() {
        let cases = [
            (
                "nested_def_path_assign",
                format!(
                    "path = \"pkg.other:f\"\n{}",
                    PROFILE_LOADER.replacen(
                        VALIDATOR_ASSIGN,
                        &format!("    def _g():\n    {VALIDATOR_ASSIGN}"),
                        1,
                    )
                ),
            ),
            (
                "nested_class_path_assign",
                format!(
                    "path = \"pkg.other:f\"\n{}",
                    PROFILE_LOADER.replacen(
                        VALIDATOR_ASSIGN,
                        &format!("    class _C:\n    {VALIDATOR_ASSIGN}"),
                        1,
                    )
                ),
            ),
            (
                "conditional_path_assign",
                format!(
                    "path = \"pkg.other:f\"\n{}",
                    PROFILE_LOADER.replacen(
                        VALIDATOR_ASSIGN,
                        &format!("    if False:\n    {VALIDATOR_ASSIGN}"),
                        1,
                    )
                ),
            ),
            (
                "callable_path_rebind_assign",
                PROFILE_LOADER.replacen(
                    VALIDATOR_ASSIGN,
                    &format!("    callable_path = \"pkg.other:f\"\n{VALIDATOR_ASSIGN}"),
                    1,
                ),
            ),
            (
                "callable_path_rebind_ann_assign",
                PROFILE_LOADER.replacen(
                    VALIDATOR_ASSIGN,
                    &format!("    callable_path: str = \"pkg.other:f\"\n{VALIDATOR_ASSIGN}"),
                    1,
                ),
            ),
            (
                "callable_path_rebind_named_expr",
                PROFILE_LOADER.replacen(
                    VALIDATOR_ASSIGN,
                    &format!(
                        "    if (callable_path := \"pkg.other:f\"):\n        pass\n{VALIDATOR_ASSIGN}"
                    ),
                    1,
                ),
            ),
            (
                "callable_path_kwargs_global",
                format!(
                    "callable_path = \"pkg.other:f\"\n{}",
                    PROFILE_LOADER.replacen(
                        VALIDATOR_DEF,
                        "def _runtime_shape_validator_accepts(validator_id, **kw):\n",
                        1,
                    )
                ),
            ),
            (
                "callable_path_posonly_param",
                PROFILE_LOADER.replacen(
                    VALIDATOR_DEF,
                    "def _runtime_shape_validator_accepts(validator_id, callable_path=None, /, **kw):\n",
                    1,
                ),
            ),
            (
                "callable_path_kwarg_param",
                PROFILE_LOADER.replacen(
                    VALIDATOR_DEF,
                    "def _runtime_shape_validator_accepts(validator_id, **callable_path):\n",
                    1,
                ),
            ),
            (
                "callable_path_shadow_nested_param",
                PROFILE_LOADER.replacen(
                    VALIDATOR_ASSIGN,
                    &format!(
                        "    def _h(callable_path=\"pkg.other:f\"):\n        return callable_path\n{VALIDATOR_ASSIGN}"
                    ),
                    1,
                ),
            ),
            (
                "table_get_dunder_self_mutate",
                format!(
                    "{PROFILE_LOADER}_LEGACY_RUNTIME_VALIDATORS.get.__self__[\"old\"] = \"pkg.other:f\"\n"
                ),
            ),
            (
                "table_get_alias",
                format!("{PROFILE_LOADER}_getter = _LEGACY_RUNTIME_VALIDATORS.get\n"),
            ),
            (
                "table_get_passed_as_arg",
                format!(
                    "{PROFILE_LOADER}getattr(_LEGACY_RUNTIME_VALIDATORS.get, \"__self__\")[\"old\"] = \"pkg.other:f\"\n"
                ),
            ),
        ];
        for (label, source) in cases {
            assert_ne!(source, PROFILE_LOADER, "{label}: fixture did not mutate");
            let facts = scan("prismaquant/serving_profiles.py", &source)
                .unwrap_or_else(|| panic!("{label}: failed to parse"));
            assert!(facts.dynamic, "{label}: lost dynamic import");
            assert!(
                facts.serving_profile_modules.is_none(),
                "{label}: call-chain proof unexpectedly succeeded"
            );
        }
    }
}
