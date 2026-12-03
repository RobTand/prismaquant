use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::LazyLock;

use regex::Regex;
use ruff_python_ast::token::TokenKind;
use ruff_python_ast::visitor::source_order::{self as visit, SourceOrderVisitor, TraversalSignal};
use ruff_python_ast::{AnyNodeRef as Node, Expr, ExprCall, ExprContext, Operator, Stmt};
use ruff_python_codegen::{Generator, Mode as CodegenMode};
use ruff_source_file::{LineEnding, LineIndex};
use ruff_text_size::{Ranged, TextSize};
use serde::Serialize;

use crate::paths::{
    REPOSITORY, References, dotted, fstring_literals, leaf, literal, name, resolve,
    visit_fstring_expressions,
};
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
struct Nodes<'a> {
    nodes: Vec<Node<'a>>,
    depth: usize,
    too_deep: bool,
}

const MAX_DEPTH: usize = 128;
pub const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;

impl<'a> SourceOrderVisitor<'a> for Nodes<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if matches!(expr, Expr::StringLiteral(_)) {
            self.nodes.push(expr.into());
        } else {
            visit::walk_expr(self, expr);
        }
    }

    fn enter_node(&mut self, node: Node<'a>) -> TraversalSignal {
        self.depth += 1;
        if self.depth <= MAX_DEPTH {
            self.nodes.push(node);
            TraversalSignal::Traverse
        } else {
            self.too_deep = true;
            TraversalSignal::Skip
        }
    }

    fn leave_node(&mut self, _: Node<'a>) {
        self.depth -= 1;
    }

    fn visit_string_literal(&mut self, _: &'a ruff_python_ast::StringLiteral) {}

    fn visit_f_string(&mut self, f: &'a ruff_python_ast::FString) {
        visit_fstring_expressions(self, f);
    }
}

fn nodes(expr: &Expr) -> Vec<Node<'_>> {
    let mut nodes = Nodes::default();
    nodes.visit_expr(expr);
    nodes.nodes
}

fn read_names(expr: &Expr) -> Vec<&str> {
    struct Children<'q, 'a>(&'q mut VecDeque<Node<'a>>);
    impl<'a> SourceOrderVisitor<'a> for Children<'_, 'a> {
        fn enter_node(&mut self, node: Node<'a>) -> TraversalSignal {
            self.0.push_back(node);
            TraversalSignal::Skip
        }
        fn visit_arguments(&mut self, args: &'a ruff_python_ast::Arguments) {
            for arg in &args.args {
                self.visit_expr(arg);
            }
            for kw in &args.keywords {
                self.visit_keyword(kw);
            }
        }
        fn visit_f_string(&mut self, f: &'a ruff_python_ast::FString) {
            visit_fstring_expressions(self, f);
        }
    }
    let mut pending = VecDeque::from([Node::from(expr)]);
    let mut names = Vec::new();
    while let Some(node) = pending.pop_front() {
        match node {
            Node::ExprName(n) => names.push(n.id.as_str()),
            Node::ExprIf(n) => pending.extend([&*n.test, &*n.body, &*n.orelse].map(Node::from)),
            Node::ExprDict(n) => pending.extend(
                n.items
                    .iter()
                    .filter_map(|item| item.key.as_ref())
                    .chain(n.items.iter().map(|item| &item.value))
                    .map(Node::from),
            ),
            _ => node.visit_source_order(&mut Children(&mut pending)),
        }
    }
    names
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
    source: &'a str,
) -> impl Iterator<Item = (Node<'a>, Cow<'a, str>)> + use<'a, 'b> {
    nodes.iter().flat_map(move |&node| {
        let folded = match node {
            Node::ExprFString(f) => fstring_literals(&f.value, source),
            _ => Vec::new(),
        };
        string(node)
            .map(Cow::Borrowed)
            .into_iter()
            .chain(folded)
            .map(move |s| (node, s))
    })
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
    source: &'a str,
    lines: LineIndex,
    aliases: Map<&'a str, Set<String>>,
    assignments: Vec<Assignment<'a>>,
    assigned: Map<&'a str, Vec<usize>>,
}

impl<'a> Bindings<'a> {
    fn new(nodes: &[Node<'a>], source: &'a str) -> Self {
        let mut result = Self {
            source,
            lines: LineIndex::from_source_text(source),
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
            pending.extend(read_names(arg));
            for node in nodes(arg) {
                match node {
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
        let mut followed = Vec::new();
        while let Some(local) = pending.pop() {
            if !seen.insert(local) {
                continue;
            }
            if let Some(bindings) = self.assigned.get(local) {
                for &id in bindings {
                    let assignment = self.assignments[id];
                    if ids.insert(id) {
                        followed.push(assignment);
                    }
                    pending.extend(read_names(assignment.value));
                }
            } else if !self.aliases.contains_key(local) && !BUILTINS.contains(local) {
                opaque = true;
            }
        }
        followed.sort_by_key(|binding| self.lines.line_index(binding.start));
        (followed, opaque, seen)
    }

    fn values(&self, arg: &'a Expr, path: &str) -> (Set<String>, bool) {
        fn values(
            value: &Expr,
            bindings: &Map<String, Set<String>>,
            filename: &str,
            source: &str,
        ) -> Set<String> {
            let parts = match value {
                Expr::List(node) => &node.elts,
                Expr::Tuple(node) => &node.elts,
                Expr::Set(node) => &node.elts,
                _ => return resolve(value, bindings, filename, source),
            };
            parts
                .iter()
                .flat_map(|part| values(part, bindings, filename, source))
                .collect()
        }
        let (followed, opaque, _) = self.follow([arg]);
        let mut bindings = Map::default();
        let filename = format!("{REPOSITORY}/{path}");
        for assignment in followed {
            for target in assignment.targets.iter().filter_map(name) {
                let paths = values(assignment.value, &bindings, &filename, self.source);
                bindings
                    .entry(target.into())
                    .or_insert_with(Set::default)
                    .extend(paths);
            }
        }
        (values(arg, &bindings, &filename, self.source), opaque)
    }

    fn references(&self, args: &[&'a Expr], path: &str) -> (Set<String>, bool, bool) {
        let (followed, opaque, _) = self.follow(args.iter().copied());
        let mut scanner = References::new(path, self.source);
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

fn imports(nodes: &[Node<'_>], source: &str, path: &str, names: &mut Set<String>) {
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
                        strings(&crate::scan::nodes(assignment.value), source)
                            .map(|(_, s)| s.into_owned()),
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

fn built_names(all_nodes: &[Node<'_>], source: &str) -> Set<String> {
    fn bare(value: &str) -> bool {
        value.ends_with(".py") && !value.contains('/')
    }
    let mut tables: Map<&str, Set<Cow<'_, str>>> = Map::default();
    let mut loops: Map<&str, Set<&str>> = Map::default();
    for &node in all_nodes {
        let Some(binding) = assignments(node) else {
            continue;
        };
        if matches!(node, Node::StmtAssign(_) | Node::StmtAnnAssign(_)) {
            for target in binding.targets.iter().filter_map(name) {
                tables.entry(target).or_default().extend(
                    strings(&nodes(binding.value), source)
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
            strings(&all, source)
                .map(|(_, s)| s)
                .filter(|s| bare(s))
                .map(Cow::into_owned),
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
                            .map(|s| s.as_ref().to_owned()),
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
    string_values: &[(Node<'_>, Cow<'_, str>)],
    opaque: bool,
    facts: &mut Facts,
) {
    let mut ignored = Set::default();
    let mut ignore = |expr: &Expr| {
        ignored.insert(Node::from(expr).as_ptr());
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
    for (node, value) in string_values {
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
    fn main_guard(expr: &Expr, source: &str) -> bool {
        const MAIN: &str = "__main__";
        if Generator::new(&Default::default(), LineEnding::Lf)
            .with_mode(CodegenMode::AstUnparse)
            .expr(expr)
            .contains(MAIN)
        {
            return true;
        }
        let condition = nodes(expr);
        strings(&condition, source).any(|(_, literal)| literal.contains(MAIN))
            || condition.iter().any(|node| {
                let Node::ExprBytesLiteral(bytes) = node else {
                    return false;
                };
                bytes
                    .value
                    .bytes()
                    .collect::<Vec<_>>()
                    .windows(MAIN.len())
                    .any(|part| part == MAIN.as_bytes())
            })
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
                Stmt::If(n) => {
                    if main_guard(&n.test, self.source) {
                        return;
                    }
                    self.visit_expr(&n.test);
                    self.visit_body(&n.body);
                    for clause in &n.elif_else_clauses {
                        if let Some(test) = &clause.test {
                            if main_guard(test, self.source) {
                                break;
                            }
                            self.visit_expr(test);
                        }
                        self.visit_body(&clause.body);
                    }
                }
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
    strings: &[(Node<'a>, Cow<'_, str>)],
    facts: &mut Facts,
) -> Vec<&'a Expr> {
    imports(all, bindings.source, path, &mut facts.names);
    let dynamic = loaders(calls, bindings, path, facts);
    let mut references = References::new(path, bindings.source);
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

fn parse(source: &str) -> Option<ruff_python_parser::Parsed<ruff_python_ast::ModModule>> {
    if source.len() > MAX_SOURCE_BYTES
        || source.starts_with('\u{feff}')
        || source.as_bytes().contains(&0)
    {
        return None;
    }
    if source.len() > MAX_DEPTH && !bounded_nesting(source) {
        return None;
    }
    ruff_python_parser::parse_module(source).ok()
}

fn bounded_nesting(source: &str) -> bool {
    use TokenKind::*;
    #[derive(Default)]
    struct Frame {
        floor: usize,
        peak: usize,
        yield_floor: usize,
        lambda_headers: usize,
        prefix_depth: usize,
        sibling_operators: u8,
        quoted: bool,
    }
    let mut lexer = ruff_python_parser::lexer::lex(source, ruff_python_parser::Mode::Module);
    let mut frames = vec![Frame::default()];
    let (mut depth, mut indentation) = (0_usize, 0_usize);
    let mut after_async = false;
    loop {
        let token = lexer.next_token();
        if matches!(token, Comment | NonLogicalNewline) {
            continue;
        }
        // Ruff recovers from an unexpected token after async by parsing another statement.
        if after_async && !matches!(token, Def | For | With) {
            return false;
        }
        after_async = token == Async;
        let at_root = frames.len() == 1;
        let frame = frames.last_mut().unwrap();
        match token {
            EndOfFile => break,
            Indent => indentation += 1,
            Dedent => indentation = indentation.saturating_sub(1),
            Newline | Semi if at_root => {
                depth = 0;
                frames[0] = Frame::default();
            }
            Lpar | Lsqb | Lbrace | FStringStart | TStringStart => {
                if frame.quoted && token == Lbrace {
                    depth = frame.floor;
                }
                depth += 1;
                frames.push(Frame {
                    floor: depth,
                    quoted: matches!(token, FStringStart | TStringStart),
                    ..Frame::default()
                });
            }
            Rpar | Rsqb | Rbrace if !at_root => {
                depth = depth.max(frames.pop().unwrap().peak);
            }
            FStringEnd | TStringEnd if frame.quoted => {
                depth = frames.pop().unwrap().floor - 1;
            }
            Comma if frame.lambda_headers == 0 => {
                frame.peak = frame.peak.max(depth);
                depth = frame.floor.max(frame.yield_floor);
                frame.prefix_depth = 0;
                frame.sibling_operators = 0;
            }
            Lambda => {
                frame.lambda_headers += 1;
                frame.prefix_depth += 1;
                depth += 1;
            }
            Colon => frame.lambda_headers = frame.lambda_headers.saturating_sub(1),
            Yield => {
                frame.prefix_depth += 1;
                depth += 1;
                frame.yield_floor = depth;
            }
            If => {
                frame.prefix_depth += 1;
                depth += 1;
            }
            Or | And | EqEqual | NotEqual | Less | LessEqual | Greater | GreaterEqual | Is | In => {
                // Ruff stores the operands of Boolean operations and comparisons as siblings.
                let operator = match token {
                    Or => 1,
                    And => 2,
                    _ => 4,
                };
                frame.sibling_operators = (frame.sibling_operators & (operator - 1)) | operator;
                frame.peak = frame.peak.max(depth);
                depth = frame.floor.max(frame.yield_floor)
                    + frame.prefix_depth
                    + frame.sibling_operators.count_ones() as usize;
            }
            Dot | Plus | Minus | Star | DoubleStar | Slash | DoubleSlash | Percent | Vbar
            | Amper | LeftShift | RightShift | CircumFlex | At | Not | Tilde | Await => depth += 1,
            _ => {}
        }
        // Keep the deepest sibling and count only the active expression chain.
        if depth + indentation > MAX_DEPTH {
            return false;
        }
    }
    true
}

fn module_nodes(body: &[Stmt]) -> Option<Vec<Node<'_>>> {
    let mut all = Nodes::default();
    all.visit_body(body);
    (!all.too_deep).then_some(all.nodes)
}

fn snippet(path: &str, text: &str, facts: &mut Facts) -> bool {
    let Some(parsed) = parse(text) else {
        return false;
    };
    let body = &parsed.syntax().body;
    let Some(all) = module_nodes(body) else {
        return false;
    };
    absorb(
        path,
        body,
        &all,
        &Bindings::new(&all, text),
        &calls(&all),
        &strings(&all, text).collect::<Vec<_>>(),
        facts,
    );
    true
}

pub fn scan(path: &str, source: &str) -> Option<Facts> {
    let parsed = parse(source)?;
    let body = &parsed.syntax().body;
    let all = module_nodes(body)?;
    let bindings = Bindings::new(&all, source);
    let calls = calls(&all);
    let strings: Vec<_> = strings(&all, source).collect();
    let mut facts = Facts::default();
    if !is_test_side(path) {
        (facts.launched, facts.uncertain_launch) = launchers(&calls, &bindings, path);
        facts.built_names = built_names(&all, source);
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
        if value.contains("import ") && !snippet(path, &dedent(&value), &mut facts) {
            for line in value.lines().filter(|line| IMPORT_LINE.is_match(line)) {
                snippet(
                    path,
                    line.split(';').next().unwrap_or("").trim(),
                    &mut facts,
                );
            }
        }
        if value.contains(".py")
            && !(matches!(node, Node::ExprStringLiteral(_)) && statements.contains(&node.as_ptr()))
        {
            facts
                .named_paths
                .extend(embedded_paths(&value).map(str::to_owned));
        }
        if imports_names && MODULE.is_match(&value) {
            facts.test_names.insert(value.into_owned());
        }
    }
    facts.whole = whole_target(body, source);
    Some(facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_template_string_preserves_literal_path() {
        let facts = scan("tests/test_driver.py", r#"config = t"data/config.json""#).unwrap();
        assert!(facts.references.contains("data/config.json"));
    }

    #[test]
    fn adjacent_template_strings_join_paths_until_an_interpolation() {
        let source = r#"
config = t"data/" t"config.json"
split = t"other/{value}" t"missing.json"
"#;
        let facts = scan("tests/test_driver.py", source).unwrap();
        assert!(facts.references.contains("data/config.json"));
        assert!(!facts.references.contains("other/missing.json"));
    }

    #[test]
    fn v2_wide_boolean_preserves_later_imports() {
        let source = format!(
            "result = ({}conditions.last)\nimport prismaquant.foo\n",
            "conditions.item or ".repeat(128)
        );
        let facts = scan("tools/driver.py", &source).expect("the or operands are siblings");
        assert!(facts.names.contains("prismaquant.foo"));
    }

    #[test]
    fn v2_caps_async_recovery_before_parsing() {
        let source = format!("{}def f(): pass\n", "async ".repeat(256));
        assert!(!bounded_nesting(&source));
        assert!(scan("tools/driver.py", &source).is_none());
        assert!(scan("tools/driver.py", "async def f(): pass\n").is_some());
    }

    #[test]
    fn v2_main_guard_folds_adjacent_bytes() {
        let facts = scan(
            "tools/plugins.py",
            "if __name__ == b\"__ma\" b\"in__\":\n    register_private()\n",
        )
        .unwrap();
        assert_eq!(facts.whole, None);
    }

    #[test]
    fn v2_debug_format_spec_contributes_a_directory_prefix() {
        let facts = scan(
            "tests/test_driver.py",
            r#"result = f"{value:{numerator/denominator=}}""#,
        )
        .unwrap();
        assert!(facts.references.contains("numerator/**"));
    }

    #[test]
    fn recheck_wide_literals_preserve_later_imports() {
        let source = format!(
            "config = [{}]\nimport prismaquant.foo\n",
            "{}, ".repeat(1024)
        );
        let facts = scan("tools/driver.py", &source).expect("the dicts are siblings");
        assert!(facts.names.contains("prismaquant.foo"));
    }

    #[test]
    fn recheck_caps_nested_yields_before_the_parser() {
        let source = format!("def g():\n    {}0\n", "yield ".repeat(256));
        assert!(!bounded_nesting(&source));
        assert!(scan("tools/driver.py", &source).is_none());
        assert!(scan("tools/driver.py", "def g():\n    yield (yield 1)\n").is_some());
    }

    #[test]
    fn recheck_main_guard_folds_adjacent_string_literals() {
        let facts = scan(
            "tools/plugins.py",
            r#"
if __name__ == "__ma" "in__":
    register_private()
"#,
        )
        .unwrap();
        assert_eq!(facts.whole, None);
    }

    #[test]
    fn recheck_debug_fstring_contributes_a_directory_prefix() {
        let facts = scan(
            "tests/test_driver.py",
            r#"result = f"{numerator/denominator=}""#,
        )
        .unwrap();
        assert!(facts.references.contains("numerator/**"));
    }

    #[test]
    fn review_main_guard_uses_the_condition_ast() {
        let facts = scan(
            "tools/plugins.py",
            "
if (
    enabled  # __main__
):
    register_plugin()
if __name__ == '\\x5f_main__':
    register_private()
",
        )
        .unwrap();
        assert_eq!(
            facts.whole.as_deref(),
            Some("a call statement at import; a register call at import")
        );
        let main = scan(
            "tools/cli.py",
            "if __name__ == '\\x5f_main__':\n    register_private()",
        )
        .unwrap();
        assert_eq!(main.whole, None);
    }

    #[test]
    fn review_adjacent_literals_supply_import_and_launch_evidence() {
        let facts = scan(
            "tests/test_launch.py",
            r#"
import subprocess
subprocess.run(["python", "-c", f"import " "prismaquant.foo"])
subprocess.run(f"python -m " "prismaquant.driver")
"#,
        )
        .unwrap();
        assert!(facts.names.contains("prismaquant.foo"));
        assert!(facts.launched_modules.contains("prismaquant.driver"));
    }

    #[test]
    fn review_same_line_bindings_keep_discovery_order() {
        let facts = scan(
            "tools/driver.py",
            "import sys\ntarget = 'tools'; base = target; sys.path.append(base)\n",
        )
        .unwrap();
        assert_eq!(facts.sys_paths, [(Set::default(), false)]);
    }

    #[test]
    fn review_rejects_nul_in_comment() {
        assert!(scan("tools/driver.py", "import os\n# hidden \0\n").is_none());
    }

    #[test]
    fn review_rejects_leading_bom() {
        assert!(scan("tools/driver.py", "\u{feff}import os\n").is_none());
    }

    #[test]
    fn review_bounds_ast_depth() {
        let code = format!("value = root{}\n", ".child".repeat(256));
        assert!(scan("tools/driver.py", &code).is_none());
        let code = format!("value = {}7{}\n", "(".repeat(256), ")".repeat(256));
        assert!(scan("tools/driver.py", &code).is_none());
        assert!(scan("tools/driver.py", "value = root.child").is_some());
    }

    #[test]
    fn review_bounds_the_source_before_lexing() {
        let source = " ".repeat(MAX_SOURCE_BYTES + 1);
        assert!(scan("tools/driver.py", &source).is_none());
    }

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
