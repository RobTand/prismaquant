use std::sync::LazyLock;

use regex::Regex;
use ruff_python_ast::visitor::source_order::{self as visit, SourceOrderVisitor, TraversalSignal};
use ruff_python_ast::{
    AnyNodeRef as Node, Expr, ExprCall, ExprContext, FStringPart, Operator, Stmt,
};
use ruff_text_size::{Ranged, TextSize};
use serde::Serialize;

use crate::paths::{REPOSITORY, References, dotted, leaf, literal, name, resolve};
use crate::{Map, Set, basename, dirname, is_test_side};

pub static STDLIB: LazyLock<Set<&str>> =
    LazyLock::new(|| include_str!("python_stdlib.txt").lines().collect());
static BUILTINS: LazyLock<Set<&str>> =
    LazyLock::new(|| include_str!("python_builtins.txt").lines().collect());
static MODULE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$").unwrap());
pub static DASH_M: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|\s)-m\s+([A-Za-z_][\w.]*)").unwrap());
static IMPORT_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(import\s+[A-Za-z_][\w.]*|from\s+[A-Za-z_.][\w.]*\s+import\s+[\w*(])").unwrap()
});
static PY_PATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"/?((?:[A-Za-z_][\w.-]*/)+[\w.-]+\.py)\b").unwrap());

pub fn embedded_paths(text: &str) -> impl Iterator<Item = &str> {
    // Rust regex has no lookbehind. Advance one character past rejected starts.
    let mut start = 0;
    std::iter::from_fn(move || {
        loop {
            let caps = PY_PATH.captures_at(text, start)?;
            let full = caps.get(0).unwrap();
            if text[..full.start()]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
            {
                start = full.start() + text[full.start()..].chars().next()?.len_utf8();
            } else {
                start = full.end();
                return Some(caps.get(1).unwrap().as_str());
            }
        }
    })
}

#[derive(Default)]
struct Nodes<'a>(Vec<Node<'a>>);

impl<'a> SourceOrderVisitor<'a> for Nodes<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if matches!(expr, Expr::StringLiteral(_)) {
            self.0.push(expr.into());
        } else {
            visit::walk_expr(self, expr);
        }
    }

    fn enter_node(&mut self, node: Node<'a>) -> TraversalSignal {
        self.0.push(node);
        TraversalSignal::Traverse
    }
}

fn nodes(expr: &Expr) -> Vec<Node<'_>> {
    let mut nodes = Nodes::default();
    nodes.visit_expr(expr);
    nodes.0
}

fn string(node: Node<'_>) -> Option<&str> {
    match node {
        Node::ExprStringLiteral(value) => Some(value.value.to_str()),
        Node::StringLiteral(value) => Some(value.as_str()),
        Node::InterpolatedStringLiteralElement(value) => Some(value.value.as_ref()),
        _ => None,
    }
}

fn strings<'a, 'b>(
    nodes: &'b [Node<'a>],
) -> impl Iterator<Item = (Node<'a>, &'a str)> + use<'a, 'b> {
    nodes
        .iter()
        .filter_map(|&node| string(node).map(|s| (node, s)))
}

#[derive(Clone, Copy)]
struct Assignment<'a> {
    targets: &'a [Expr],
    value: &'a Expr,
    start: TextSize,
}

fn assignments(node: Node<'_>) -> Option<Assignment<'_>> {
    let (targets, value, start) = match node {
        Node::StmtAssign(node) => (&node.targets[..], &*node.value, node.start()),
        Node::StmtAnnAssign(node) => (
            std::slice::from_ref(&*node.target),
            node.value.as_deref()?,
            node.start(),
        ),
        Node::StmtFor(node) => (
            std::slice::from_ref(&*node.target),
            &*node.iter,
            node.target.start(),
        ),
        Node::Comprehension(node) => (
            std::slice::from_ref(&node.target),
            &node.iter,
            node.target.start(),
        ),
        Node::WithItem(node) => {
            let target = node.optional_vars.as_deref()?;
            (
                std::slice::from_ref(target),
                &node.context_expr,
                target.start(),
            )
        }
        _ => return None,
    };
    Some(Assignment {
        targets,
        value,
        start,
    })
}

fn root_name(name: &str) -> &str {
    name.split('.').next().unwrap_or("")
}

struct Bindings<'a> {
    aliases: Map<&'a str, Set<String>>,
    assignments: Vec<Assignment<'a>>,
    assigned: Map<&'a str, Vec<usize>>,
}

impl<'a> Bindings<'a> {
    fn new(nodes: &[Node<'a>]) -> Self {
        let mut result = Self {
            aliases: Map::default(),
            assignments: Vec::new(),
            assigned: Map::default(),
        };
        result
            .aliases
            .entry("__import__")
            .or_default()
            .insert("__import__".into());
        for &node in nodes {
            match node {
                Node::StmtImport(node) => {
                    for alias in &node.names {
                        let full = alias.name.as_str();
                        let (local, meaning) = alias
                            .asname
                            .as_ref()
                            .map_or((root_name(full), root_name(full)), |local| {
                                (local.as_str(), full)
                            });
                        result
                            .aliases
                            .entry(local)
                            .or_default()
                            .insert(meaning.into());
                    }
                }
                Node::StmtImportFrom(node) if node.level == 0 => {
                    if let Some(module) = &node.module {
                        for alias in &node.names {
                            let local = alias.asname.as_ref().unwrap_or(&alias.name).as_str();
                            result
                                .aliases
                                .entry(local)
                                .or_default()
                                .insert(format!("{module}.{}", alias.name));
                        }
                    }
                }
                _ => {}
            }
            if let Some(binding) = assignments(node) {
                for target in binding.targets {
                    if let Some(local) = name(target) {
                        result
                            .assigned
                            .entry(local)
                            .or_default()
                            .push(result.assignments.len());
                        continue;
                    }
                    for local in
                        crate::scan::nodes(target)
                            .into_iter()
                            .filter_map(|node| match node {
                                Node::ExprName(n) if n.ctx == ExprContext::Store => {
                                    Some(n.id.as_str())
                                }
                                _ => None,
                            })
                    {
                        result
                            .assigned
                            .entry(local)
                            .or_default()
                            .push(result.assignments.len());
                    }
                }
                result.assignments.push(binding);
            }
        }
        result
    }

    fn meanings(&self, func: &Expr) -> Vec<String> {
        let call = dotted(func);
        let prefix = root_name(&call);
        let suffix = &call[prefix.len()..];
        self.aliases
            .get(prefix)
            .into_iter()
            .flatten()
            .map(|alias| format!("{alias}{suffix}"))
            .collect()
    }

    fn follow(
        &self,
        arguments: impl IntoIterator<Item = &'a Expr>,
    ) -> (Vec<Assignment<'a>>, bool, Set<&'a str>) {
        let mut pending = Vec::new();
        let mut opaque = false;
        for arg in arguments {
            for node in nodes(arg) {
                match node {
                    Node::ExprName(n) => pending.push(n.id.as_str()),
                    Node::ExprCall(call)
                        if !matches!(
                            leaf(&call.func),
                            "str"
                                | "Path"
                                | "PurePath"
                                | "PosixPath"
                                | "PurePosixPath"
                                | "fspath"
                                | "resolve"
                                | "absolute"
                                | "list"
                                | "tuple"
                                | "join"
                                | "joinpath"
                                | "format"
                                | "sorted"
                                | "quote"
                                | "abspath"
                                | "realpath"
                                | "normpath"
                                | "expanduser"
                                | "parent"
                        ) =>
                    {
                        opaque = true
                    }
                    _ => {}
                }
            }
        }
        let mut seen = Set::default();
        let mut ids = Set::default();
        while let Some(local) = pending.pop() {
            if !seen.insert(local) {
                continue;
            }
            if let Some(bindings) = self.assigned.get(local) {
                for &id in bindings {
                    if ids.insert(id) {
                        pending.extend(nodes(self.assignments[id].value).into_iter().filter_map(
                            |node| match node {
                                Node::ExprName(n) => Some(n.id.as_str()),
                                _ => None,
                            },
                        ));
                    }
                }
            } else if !self.aliases.contains_key(local) && !BUILTINS.contains(local) {
                opaque = true;
            }
        }
        let mut followed: Vec<_> = ids.into_iter().map(|id| self.assignments[id]).collect();
        followed.sort_unstable_by_key(|binding| binding.start);
        (followed, opaque, seen)
    }

    fn values(&self, arg: &'a Expr, path: &str) -> (Set<String>, bool) {
        fn values(
            value: &Expr,
            bindings: &Map<String, Set<String>>,
            filename: &str,
        ) -> Set<String> {
            let parts = match value {
                Expr::List(node) => &node.elts,
                Expr::Tuple(node) => &node.elts,
                Expr::Set(node) => &node.elts,
                _ => return resolve(value, bindings, filename),
            };
            parts
                .iter()
                .flat_map(|part| values(part, bindings, filename))
                .collect()
        }
        let (followed, opaque, _) = self.follow([arg]);
        let mut bindings = Map::default();
        let filename = format!("{REPOSITORY}/{path}");
        for assignment in followed {
            for target in assignment.targets.iter().filter_map(name) {
                let paths = values(assignment.value, &bindings, &filename);
                bindings
                    .entry(target.into())
                    .or_insert_with(Set::default)
                    .extend(paths);
            }
        }
        (values(arg, &bindings, &filename), opaque)
    }

    fn references(&self, args: &[&'a Expr], path: &str) -> (Set<String>, bool, bool) {
        let (followed, opaque, _) = self.follow(args.iter().copied());
        let mut scanner = References::new(path);
        let mut compound = false;
        for assignment in followed {
            scanner.assignment(assignment.targets, Some(assignment.value));
            compound |= assignment
                .targets
                .iter()
                .any(|target| name(target).is_none());
        }
        for arg in args {
            scanner.visit_expr(arg);
        }
        (scanner.found, opaque, compound)
    }
}

fn slice_prefix<'a, 'b>(parts: &'a [&'b str], level: usize) -> &'a [&'b str] {
    // Python's parts[:len(parts) - level + 1] also accepts a negative stop.
    let n = parts.len() + 1;
    &parts[..if level <= n {
        (n - level).min(parts.len())
    } else {
        parts.len().saturating_sub(level - n)
    }]
}

pub fn relative_module(package: &str, module: &str) -> String {
    let clean = module.trim_start_matches('.');
    let parts: Vec<_> = package.split('.').collect();
    let prefix = slice_prefix(&parts, module.len() - clean.len());
    prefix
        .iter()
        .copied()
        .chain([clean])
        .collect::<Vec<_>>()
        .join(".")
}

fn imports(nodes: &[Node<'_>], path: &str, names: &mut Set<String>) {
    for &node in nodes {
        match node {
            Node::StmtImport(node) => {
                names.extend(node.names.iter().map(|alias| alias.name.to_string()))
            }
            Node::StmtImportFrom(node) => {
                let module = node.module.as_ref().map_or("", |m| m.as_str());
                let prefix = if node.level == 0 {
                    module.to_owned()
                } else {
                    let dirs: Vec<_> = dirname(path).split('/').filter(|p| !p.is_empty()).collect();
                    slice_prefix(&dirs, node.level as usize)
                        .iter()
                        .copied()
                        .chain((!module.is_empty()).then_some(module))
                        .collect::<Vec<_>>()
                        .join(".")
                };
                if !prefix.is_empty() {
                    names.insert(prefix.clone());
                }
                names.extend(node.names.iter().map(|alias| {
                    if prefix.is_empty() {
                        alias.name.to_string()
                    } else {
                        format!("{prefix}.{}", alias.name)
                    }
                }));
            }
            Node::StmtAssign(_) | Node::StmtAnnAssign(_) => {
                if let Some(assignment) = assignments(node)
                    && assignment
                        .targets
                        .iter()
                        .any(|target| name(target) == Some("pytest_plugins"))
                {
                    names.extend(
                        strings(&crate::scan::nodes(assignment.value)).map(|(_, s)| s.into()),
                    );
                }
            }
            _ => {}
        }
    }
}

fn slot<'a>(call: &'a ExprCall, position: usize, keyword: &str) -> Option<&'a Expr> {
    call.arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().is_some_and(|arg| arg.as_str() == keyword))
        .map(|kw| &kw.value)
        .or_else(|| call.arguments.args.get(position))
}

fn loaders<'a>(
    calls: &[&'a ExprCall],
    bindings: &Bindings<'a>,
    path: &str,
    facts: &mut Facts,
) -> Vec<&'a Expr> {
    let mut dynamic = Vec::new();
    for call in calls {
        for meaning in bindings.meanings(&call.func) {
            if matches!(meaning.as_str(), "importlib.import_module" | "__import__")
                && let Some(target) = slot(call, 0, "name")
            {
                match literal(target) {
                    Some(module)
                        if module.starts_with('.') && meaning == "importlib.import_module" =>
                    {
                        if let Some(package) = slot(call, 1, "package").and_then(literal) {
                            facts.names.insert(
                                relative_module(package, module)
                                    .trim_end_matches('.')
                                    .into(),
                            );
                        } else {
                            dynamic.push(target);
                        }
                    }
                    Some(module) => {
                        facts.names.insert(module.into());
                    }
                    None => dynamic.push(target),
                }
            }
            let (position, keyword) = match meaning.as_str() {
                "importlib.util.spec_from_file_location" => (1, "location"),
                "importlib.machinery.SourceFileLoader"
                | "importlib.machinery.SourcelessFileLoader" => (1, "path"),
                "runpy.run_path" => (0, "path_name"),
                _ => continue,
            };
            if let Some(target) = slot(call, position, keyword) {
                let (mut paths, _, compound) = bindings.references(&[target], path);
                if compound {
                    let extra: Vec<_> = paths
                        .iter()
                        .filter_map(|value| {
                            if value.ends_with(".py") {
                                Some(format!("**/{}", basename(value)))
                            } else if !value.contains("**") {
                                Some(format!("{}/**", value.trim_end_matches('/')))
                            } else {
                                None
                            }
                        })
                        .collect();
                    paths.extend(extra);
                }
                facts.loaders.extend(paths);
            }
        }
    }
    dynamic
}

fn sequence(expr: &Expr) -> Option<&[Expr]> {
    match expr {
        Expr::List(n) => Some(&n.elts),
        Expr::Tuple(n) => Some(&n.elts),
        _ => None,
    }
}

fn arguments(call: &ExprCall) -> impl Iterator<Item = &Expr> {
    call.arguments
        .args
        .iter()
        .chain(call.arguments.keywords.iter().map(|kw| &kw.value))
}

fn launchers<'a>(
    calls: &[&'a ExprCall],
    bindings: &Bindings<'a>,
    path: &str,
) -> (Set<String>, bool) {
    let mut launched = Set::default();
    let mut uncertain = false;
    for call in calls {
        if !bindings.meanings(&call.func).iter().any(|m| {
            matches!(
                m.as_str(),
                "subprocess.run"
                    | "subprocess.Popen"
                    | "subprocess.call"
                    | "subprocess.check_call"
                    | "subprocess.check_output"
                    | "os.execv"
                    | "os.execve"
                    | "os.execvp"
                    | "os.execvpe"
                    | "os.execl"
                    | "os.execle"
                    | "os.execlp"
                    | "os.execlpe"
                    | "os.spawnv"
                    | "os.spawnve"
                    | "os.spawnvp"
                    | "os.spawnvpe"
                    | "os.posix_spawn"
                    | "os.posix_spawnp"
                    | "os.system"
                    | "runpy.run_path"
                    | "runpy.run_module"
                    | "importlib.util.spec_from_file_location"
                    | "importlib.machinery.SourceFileLoader"
                    | "asyncio.create_subprocess_exec"
                    | "asyncio.create_subprocess_shell"
            )
        }) {
            continue;
        }
        let args = &call.arguments.args;
        if matches!(
            args.first()
                .or_else(|| slot(call, 0, "args"))
                .and_then(sequence)
                .and_then(|seq| seq.first())
                .and_then(literal),
            Some("git" | "nvidia-smi")
        ) && args.len() < 6
            && !args.iter().any(|arg| matches!(arg, Expr::Starred(_)))
            && !call.arguments.keywords.iter().any(|kw| {
                kw.arg
                    .as_ref()
                    .is_none_or(|arg| matches!(arg.as_str(), "shell" | "executable"))
            })
        {
            continue;
        }
        let args: Vec<_> = arguments(call).collect();
        let (paths, opaque, _) = bindings.references(&args, path);
        launched.extend(paths);
        uncertain |= opaque;
    }
    (launched, uncertain)
}

fn built_names(all_nodes: &[Node<'_>]) -> Set<String> {
    fn bare(value: &str) -> bool {
        value.ends_with(".py") && !value.contains('/')
    }
    let mut tables: Map<&str, Set<&str>> = Map::default();
    let mut loops: Map<&str, Set<&str>> = Map::default();
    for &node in all_nodes {
        let Some(binding) = assignments(node) else {
            continue;
        };
        if matches!(node, Node::StmtAssign(_) | Node::StmtAnnAssign(_)) {
            for target in binding.targets.iter().filter_map(name) {
                tables.entry(target).or_default().extend(
                    strings(&nodes(binding.value))
                        .map(|(_, s)| s)
                        .filter(|s| bare(s)),
                );
            }
        }
        if matches!(node, Node::Comprehension(_)) || matches!(node, Node::StmtFor(n) if !n.is_async)
        {
            let reads: Set<_> = nodes(binding.value)
                .into_iter()
                .filter_map(|node| match node {
                    Node::ExprName(n) => Some(n.id.as_str()),
                    _ => None,
                })
                .collect();
            for target in binding.targets {
                for node in nodes(target) {
                    if let Node::ExprName(n) = node {
                        loops.entry(n.id.as_str()).or_default().extend(&reads);
                    }
                }
            }
        }
    }
    let mut found = Set::default();
    let mut collect = |expr| {
        let all = nodes(expr);
        found.extend(
            strings(&all)
                .map(|(_, s)| s)
                .filter(|s| bare(s))
                .map(str::to_owned),
        );
        for node in all {
            if let Node::ExprName(n) = node {
                for local in [n.id.as_str()]
                    .into_iter()
                    .chain(loops.get(n.id.as_str()).into_iter().flatten().copied())
                {
                    found.extend(
                        tables
                            .get(local)
                            .into_iter()
                            .flatten()
                            .map(|s| (*s).to_owned()),
                    );
                }
            }
        }
    };
    for &node in all_nodes {
        match node {
            Node::ExprBinOp(n) if n.op == Operator::Div => collect(&n.right),
            Node::ExprCall(call)
                if matches!(
                    leaf(&call.func),
                    "joinpath"
                        | "join"
                        | "open"
                        | "Path"
                        | "PurePath"
                        | "with_name"
                        | "copy"
                        | "copy2"
                        | "copyfile"
                        | "read_text"
                        | "read_bytes"
                ) =>
            {
                for arg in arguments(call) {
                    collect(arg);
                }
            }
            _ => {}
        }
    }
    found
}

fn module_launches(
    all: &[Node<'_>],
    string_values: &[(Node<'_>, &str)],
    opaque: bool,
    facts: &mut Facts,
) {
    let mut ignored = Set::default();
    let mut ignore = |expr: &Expr| {
        if let Expr::FString(n) = expr {
            for part in &n.value {
                match part {
                    FStringPart::Literal(s) => {
                        ignored.insert(Node::from(s).as_ptr());
                    }
                    FStringPart::FString(f) => {
                        ignored.extend(f.elements.iter().map(|e| Node::from(e).as_ptr()))
                    }
                }
            }
        } else {
            ignored.insert(Node::from(expr).as_ptr());
        }
    };
    for &node in all {
        match node {
            Node::ExprCompare(n) if !opaque => {
                ignore(&n.left);
                for expr in &n.comparators {
                    ignore(expr);
                }
            }
            Node::StmtExpr(n) => ignore(&n.value),
            Node::ExprCall(n) => {
                for kw in &n.arguments.keywords {
                    if kw
                        .arg
                        .as_ref()
                        .is_some_and(|a| matches!(a.as_str(), "help" | "description" | "epilog"))
                    {
                        ignore(&kw.value);
                    }
                }
                if name(&n.func) == Some("print") {
                    for arg in &n.arguments.args {
                        ignore(arg);
                    }
                }
                facts.child_pytest |= leaf(&n.func) == "main" && dotted(&n.func) == "pytest.main";
            }
            _ => {}
        }
    }
    for &node in all {
        let items = match node {
            Node::ExprList(n) => &n.elts,
            Node::ExprTuple(n) => &n.elts,
            _ => continue,
        };
        if ignored.contains(&node.as_ptr()) {
            continue;
        }
        for pair in items.windows(2) {
            if literal(&pair[0]) == Some("-m")
                && let Some(value) = literal(&pair[1])
                && MODULE.is_match(value)
            {
                facts.launched_modules.insert(value.into());
            }
        }
    }
    for &(node, value) in string_values {
        if value.contains("-m") && !ignored.contains(&node.as_ptr()) {
            facts.launched_modules.extend(
                DASH_M
                    .captures_iter(value)
                    .map(|capture| capture[1].to_owned()),
            );
        }
    }
    facts.child_pytest |= facts.launched_modules.contains("pytest");
}

#[derive(Default, Serialize)]
pub struct Facts {
    pub names: Set<String>,
    pub loaders: Set<String>,
    pub references: Set<String>,
    pub siblings: Set<String>,
    pub launched: Set<String>,
    pub launched_modules: Set<String>,
    pub child_pytest: bool,
    pub dynamic: bool,
    pub lane_plugins: bool,
    pub uncertain_launch: bool,
    pub built_names: Set<String>,
    pub sys_paths: Vec<(Set<String>, bool)>,
    pub named_paths: Set<String>,
    pub test_names: Set<String>,
    pub runs_command: bool,
    pub redirects: Set<String>,
    pub lazy: Vec<(String, String)>,
    pub lazy_followed: bool,
    pub whole: Option<String>,
}

fn lazy_exports(body: &[Stmt]) -> Option<(&str, Vec<(String, String)>)> {
    if !body.iter().any(|stmt| matches!(stmt, Stmt::FunctionDef(n) if !n.is_async && n.name.as_str() == "__getattr__")) {
        return None;
    }
    for stmt in body {
        if !matches!(stmt, Stmt::Assign(_) | Stmt::AnnAssign(_)) {
            continue;
        }
        if let Some(Assignment {
            targets: [target],
            value: Expr::Dict(dict),
            ..
        }) = assignments(stmt.into())
            && let Some(table) = name(target)
            && !dict.items.is_empty()
            && let Some(pairs) = dict
                .items
                .iter()
                .map(|item| {
                    let key = literal(item.key.as_ref()?)?;
                    let value = literal(&item.value)?;
                    value
                        .starts_with('.')
                        .then(|| (key.to_owned(), value.to_owned()))
                })
                .collect::<Option<Vec<_>>>()
        {
            return Some((table, pairs));
        }
    }
    None
}

fn whole_target(body: &[Stmt], source: &str) -> Option<String> {
    struct ImportTime<'a> {
        source: &'a str,
        statement: bool,
        register: bool,
    }
    fn register(expr: &Expr) -> bool {
        let func = expr.as_call_expr().map_or(expr, |call| &call.func);
        leaf(func).contains("register")
    }
    impl<'a> SourceOrderVisitor<'a> for ImportTime<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::FunctionDef(f) => {
                    for decorator in &f.decorator_list {
                        self.register |= register(&decorator.expression);
                        self.visit_expr(&decorator.expression);
                    }
                    for param in f.parameters.posonlyargs.iter().chain(&f.parameters.args) {
                        if let Some(default) = &param.default {
                            self.visit_expr(default);
                        }
                    }
                }
                Stmt::ClassDef(c) => {
                    self.register |= c.decorator_list.iter().any(|d| register(&d.expression));
                    visit::walk_stmt(self, stmt);
                }
                Stmt::If(n) if self.source[n.test.range()].contains("__main__") => {}
                Stmt::Expr(n) => {
                    self.statement |= matches!(&*n.value, Expr::Call(_));
                    self.visit_expr(&n.value);
                }
                _ => visit::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            if !matches!(expr, Expr::Lambda(_)) {
                self.register |= matches!(expr, Expr::Call(_)) && register(expr);
                visit::walk_expr(self, expr);
            }
        }
    }
    let mut scanner = ImportTime {
        source,
        statement: false,
        register: false,
    };
    scanner.visit_body(body);
    match (scanner.statement, scanner.register) {
        (true, true) => Some("a call statement at import; a register call at import".into()),
        (true, false) => Some("a call statement at import".into()),
        (false, true) => Some("a register call at import".into()),
        (false, false) => None,
    }
}

fn dedent(text: &str) -> String {
    let margin = text
        .lines()
        .filter_map(|line| {
            let rest = line.trim_start_matches([' ', '\t']);
            (!rest.is_empty()).then_some(&line[..line.len() - rest.len()])
        })
        .reduce(|left, right| {
            let common = left
                .bytes()
                .zip(right.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            &left[..common]
        })
        .unwrap_or("");
    let mut result = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let content = line.strip_suffix('\n').unwrap_or(line);
        if content.trim_matches([' ', '\t']).is_empty() {
            if line.ends_with('\n') {
                result.push('\n');
            }
        } else {
            result.push_str(line.strip_prefix(margin).unwrap_or(line));
        }
    }
    result
}

fn absorb<'a>(
    path: &str,
    body: &'a [Stmt],
    all: &[Node<'a>],
    bindings: &Bindings<'a>,
    calls: &[&'a ExprCall],
    strings: &[(Node<'a>, &str)],
    facts: &mut Facts,
) -> Vec<&'a Expr> {
    imports(all, path, &mut facts.names);
    let dynamic = loaders(calls, bindings, path, facts);
    let mut references = References::new(path);
    references.visit_body(body);
    facts.references.extend(references.found);
    module_launches(all, strings, facts.uncertain_launch, facts);
    dynamic
}

fn calls<'a>(all: &[Node<'a>]) -> Vec<&'a ExprCall> {
    all.iter()
        .filter_map(|node| match node {
            Node::ExprCall(n) => Some(*n),
            _ => None,
        })
        .collect()
}

fn snippet(path: &str, text: &str, facts: &mut Facts) -> bool {
    let Ok(parsed) = ruff_python_parser::parse_module(text) else {
        return false;
    };
    let body = &parsed.syntax().body;
    let mut all = Nodes::default();
    all.visit_body(body);
    let all = all.0;
    absorb(
        path,
        body,
        &all,
        &Bindings::new(&all),
        &calls(&all),
        &strings(&all).collect::<Vec<_>>(),
        facts,
    );
    true
}

pub fn scan(path: &str, source: &str) -> Option<Facts> {
    let parsed = ruff_python_parser::parse_module(source).ok()?;
    let body = &parsed.syntax().body;
    let mut all = Nodes::default();
    all.visit_body(body);
    let all = all.0;
    let bindings = Bindings::new(&all);
    let calls = calls(&all);
    let strings: Vec<_> = strings(&all).collect();
    let mut facts = Facts::default();
    if !is_test_side(path) {
        (facts.launched, facts.uncertain_launch) = launchers(&calls, &bindings, path);
        facts.built_names = built_names(&all);
    }
    let dynamic = absorb(path, body, &all, &bindings, &calls, &strings, &mut facts);
    facts.dynamic = !dynamic.is_empty();
    facts.lane_plugins = path == "prismaquant/lane_spec.py"
        && facts.dynamic
        && dynamic.iter().all(|value| dotted(value) == "spec.plugin");
    if basename(path) == "__init__.py" {
        if let Some((table, exports)) = lazy_exports(body) {
            facts.lazy_followed = dynamic
                .iter()
                .all(|value| bindings.follow([*value]).2.contains(table));
            facts.lazy = exports;
        }
        for stmt in body {
            if let Stmt::Assign(n) = stmt
                && n.targets
                    .iter()
                    .any(|target| name(target) == Some("__path__"))
                && let Some(items) = sequence(&n.value)
            {
                for item in items {
                    facts.redirects.extend(bindings.values(item, path).0);
                }
            }
        }
    }
    let mut imports_names = false;
    for call in calls {
        let func = leaf(&call.func);
        if matches!(func, "insert" | "append" | "addsitedir")
            && let Some(arg) = call.arguments.args.last()
            && matches!(
                dotted(&call.func).as_ref(),
                "sys.path.insert" | "sys.path.append" | "site.addsitedir"
            )
        {
            facts.sys_paths.push(bindings.values(arg, path));
        }
        if func == "with_name"
            && matches!(&*call.func, Expr::Attribute(_))
            && let Some(value) = call.arguments.args.first().and_then(literal)
        {
            facts.siblings.insert(value.into());
        }
        imports_names |= matches!(
            func,
            "import_module"
                | "__import__"
                | "spec_from_file_location"
                | "SourceFileLoader"
                | "run_path"
                | "run_module"
        );
        facts.runs_command |= matches!(
            func,
            "run" | "Popen" | "check_call" | "check_output" | "call"
        );
    }
    let statements: Set<_> = all
        .iter()
        .filter_map(|node| match node {
            Node::StmtExpr(n) => Some(Node::from(&*n.value).as_ptr()),
            _ => None,
        })
        .collect();
    for (node, value) in strings {
        if value.contains("import ") && !snippet(path, &dedent(value), &mut facts) {
            for line in value.lines().filter(|line| IMPORT_LINE.is_match(line)) {
                snippet(
                    path,
                    line.split(';').next().unwrap_or("").trim(),
                    &mut facts,
                );
            }
        }
        if value.contains(".py") && !statements.contains(&node.as_ptr()) {
            facts
                .named_paths
                .extend(embedded_paths(value).map(str::to_owned));
        }
        if imports_names && MODULE.is_match(value) {
            facts.test_names.insert(value.into());
        }
    }
    facts.whole = whole_target(body, source);
    Some(facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_imports_paths_and_launch_arguments() {
        let facts = scan(
            "tools/runner.py",
            r#"
from pathlib import Path
from importlib import import_module as plugin
from runpy import run_path as run
import subprocess

ROOT = Path(__file__).resolve().parents[1]
for candidate in ["tools/a.py", "tools/b.py"]:
    run(ROOT / candidate)
plugin(".quant", "prismaquant")
plugin(computed)
subprocess.run(["python", "-m", "tools.driver"])
subprocess.run(["python", "-c", "import prismaquant.snippet"])
path = Path(__file__).with_name("peer.json")
"#,
        )
        .unwrap();
        for name in ["prismaquant.quant", "prismaquant.snippet", "runpy.run_path"] {
            assert!(facts.names.contains(name), "{name}");
        }
        for path in ["tools/a.py", "tools/b.py", "tools/peer.json"] {
            assert!(facts.references.contains(path), "{path}");
        }
        assert!(facts.loaders.contains("tools/b.py"));
        assert!(facts.launched.contains("tools/a.py"));
        assert!(facts.siblings.contains("peer.json"));
        assert!(facts.launched_modules.contains("tools.driver"));
        assert!(facts.dynamic);
    }

    #[test]
    fn retains_path_branches_and_masks_local_names() {
        let facts = scan(
            "tests/test_refs.py",
            r#"
from pathlib import Path
choice = Path(__file__).parents[1] / "before"
if condition:
    choice = Path(__file__).parents[1] / "one"
elif another:
    choice = Path(__file__).parents[1] / "two"
else:
    choice = Path(__file__).parents[1] / "three"
stream = choice / "record.json"
def test_input(choice):
    stream = choice / "isolated.json"
"#,
        )
        .unwrap();
        for dir in ["one", "two", "three"] {
            assert!(facts.references.contains(&format!("{dir}/record.json")));
            assert!(!facts.references.contains(&format!("{dir}/isolated.json")));
        }
        assert!(!facts.references.contains("before/record.json"));
        assert!(facts.references.contains("**/isolated.json"));
    }
}
