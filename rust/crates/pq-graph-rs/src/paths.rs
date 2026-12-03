use std::borrow::Cow;

use ruff_python_ast::visitor::source_order::{self as visit, SourceOrderVisitor, TraversalSignal};
use ruff_python_ast::{
    AnyNodeRef, Expr, ExprContext, ExprRef, FStringPart, InterpolatedStringElement, Number,
    Operator, Stmt,
};
use ruff_text_size::Ranged;

use crate::{Map, Set, dirname, join};

pub const REPOSITORY: &str = "/__pb_gate_repository__";
type Bindings = Map<String, Set<String>>;

pub fn normalize(path: &str) -> String {
    if !path.is_empty() && !path.contains('/') {
        return path.into();
    }
    let prefix = if path.starts_with("//") && !path.starts_with("///") {
        "//"
    } else if path.starts_with('/') {
        "/"
    } else {
        ""
    };
    let mut parts = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|last| *last != "..") => {
                parts.pop();
            }
            ".." if !prefix.is_empty() => {}
            _ => parts.push(part),
        }
    }
    if prefix.is_empty() && parts.is_empty() {
        return ".".into();
    }
    format!("{prefix}{}", parts.join("/"))
}

pub fn literal(expr: &Expr) -> Option<&str> {
    expr.as_string_literal_expr()
        .map(|node| node.value.to_str())
}

enum FStringPiece<'a> {
    Literal(Cow<'a, str>),
    Interpolation,
}

#[derive(Default)]
struct FStringPieces<'a> {
    pieces: Vec<FStringPiece<'a>>,
    pending: Cow<'a, str>,
}

impl<'a> FStringPieces<'a> {
    fn append(&mut self, text: &'a str) {
        if self.pending.is_empty() {
            self.pending = Cow::Borrowed(text);
        } else if !text.is_empty() {
            self.pending.to_mut().push_str(text);
        }
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            self.pieces
                .push(FStringPiece::Literal(std::mem::take(&mut self.pending)));
        }
    }

    fn add_elements(
        &mut self,
        elements: impl IntoIterator<Item = &'a InterpolatedStringElement>,
        source: &'a str,
    ) {
        for element in elements {
            if let Some(literal) = element.as_literal() {
                self.append(literal.value.as_ref());
            } else if let Some(interpolation) = element.as_interpolation() {
                if let Some(debug) = &interpolation.debug_text {
                    self.append(&debug.leading);
                    self.append(&source[interpolation.expression.range()]);
                    self.append(&debug.trailing);
                }
                self.flush();
                self.pieces.push(FStringPiece::Interpolation);
            }
        }
    }

    fn finish(mut self) -> Vec<FStringPiece<'a>> {
        self.flush();
        self.pieces
    }
}

fn fstring_pieces<'a>(
    value: &'a ruff_python_ast::FStringValue,
    source: &'a str,
) -> Vec<FStringPiece<'a>> {
    let mut pieces = FStringPieces::default();
    for part in value {
        match part {
            FStringPart::Literal(s) => pieces.append(s.as_str()),
            FStringPart::FString(f) => pieces.add_elements(&f.elements, source),
        }
    }
    pieces.finish()
}

fn fstring_reference(pieces: &[FStringPiece<'_>]) -> Option<String> {
    match pieces {
        [] => Some(String::new()),
        [FStringPiece::Interpolation, ..] => None,
        [FStringPiece::Literal(text)] => Some(text.to_string()),
        [FStringPiece::Literal(prefix), ..] => prefix
            .rsplit_once('/')
            .filter(|(dir, _)| !dir.is_empty())
            .map(|(dir, _)| format!("{dir}/**")),
    }
}

pub fn fstring_literals<'a>(
    value: &'a ruff_python_ast::FStringValue,
    source: &'a str,
) -> Vec<Cow<'a, str>> {
    fstring_pieces(value, source)
        .into_iter()
        .filter_map(|piece| match piece {
            FStringPiece::Literal(text) => Some(text),
            FStringPiece::Interpolation => None,
        })
        .collect()
}

pub fn visit_fstring_expressions<'a>(
    visitor: &mut impl SourceOrderVisitor<'a>,
    f: &'a ruff_python_ast::FString,
) {
    for element in &f.elements {
        if element.as_interpolation().is_some() {
            visitor.visit_interpolated_string_element(element);
        }
    }
}

pub fn name(expr: &Expr) -> Option<&str> {
    expr.as_name_expr().map(|node| node.id.as_str())
}

pub fn leaf(expr: &Expr) -> &str {
    match expr {
        Expr::Name(node) => node.id.as_str(),
        Expr::Attribute(node) => node.attr.as_str(),
        _ => "",
    }
}

pub fn dotted(expr: &Expr) -> Cow<'_, str> {
    match expr {
        Expr::Name(node) => Cow::Borrowed(node.id.as_str()),
        Expr::Attribute(node) => Cow::Owned(format!("{}.{}", dotted(&node.value), node.attr)),
        _ => Cow::Borrowed(""),
    }
}

fn one(value: impl Into<String>) -> Set<String> {
    [value.into()].into_iter().collect()
}

fn join_values(bases: &Set<String>, tails: &Set<String>) -> Set<String> {
    fn options(values: &Set<String>) -> impl Iterator<Item = Option<&str>> {
        values
            .iter()
            .map(|s| Some(s.as_str()))
            .chain(values.is_empty().then_some(None))
    }
    let mut found = Set::default();
    for base in options(bases) {
        for tail in options(tails) {
            let value = match (base, tail) {
                (Some(base), _) if base == "**" || base.ends_with("/**") => base.into(),
                (Some(base), None) if !base.is_empty() => {
                    format!("{}/**", base.trim_end_matches('/'))
                }
                (None, Some(tail)) if tail.starts_with('/') => tail.into(),
                (None, Some(tail)) => format!("**/{tail}"),
                (Some(base), Some(tail)) => normalize(&join(base, tail)),
                _ => continue,
            };
            found.insert(value);
        }
    }
    found
}

pub fn resolve(expr: &Expr, bindings: &Bindings, filename: &str, source: &str) -> Set<String> {
    match ExprRef::from(expr) {
        ExprRef::StringLiteral(node) => one(node.value.to_str()),
        ExprRef::Name(node) if node.id.as_str() == "__file__" => one(filename),
        ExprRef::Name(node) => bindings.get(node.id.as_str()).cloned().unwrap_or_default(),
        ExprRef::BinOp(node) if node.op == Operator::Mod => {
            resolve(&node.left, bindings, filename, source)
                .into_iter()
                .filter_map(|value| {
                    let prefix = value.split('%').next().unwrap_or("");
                    prefix
                        .contains('/')
                        .then(|| format!("{}/**", dirname(prefix).trim_end_matches('/')))
                })
                .collect()
        }
        ExprRef::BinOp(node) if node.op == Operator::Div => join_values(
            &resolve(&node.left, bindings, filename, source),
            &resolve(&node.right, bindings, filename, source),
        ),
        ExprRef::Attribute(node) if node.attr.as_str() == "parent" => {
            parents(resolve(&node.value, bindings, filename, source), true)
        }
        ExprRef::Subscript(node) => {
            if let (Expr::Attribute(base), Expr::NumberLiteral(index)) =
                (&*node.value, &*node.slice)
                && base.attr.as_str() == "parents"
                && let Number::Int(index) = &index.value
            {
                let mut values = resolve(&base.value, bindings, filename, source);
                let count = filename.bytes().filter(|c| *c == b'/').count();
                let depth = index
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(count);
                for _ in 0..=depth.min(count) {
                    values = parents(values, false);
                }
                return values;
            }
            Set::default()
        }
        ExprRef::FString(node) => fstring_reference(&fstring_pieces(&node.value, source))
            .into_iter()
            .collect(),
        ExprRef::Call(node) => {
            let kind = leaf(&node.func);
            let args = &node.arguments.args;
            let constructor = matches!(kind, "Path" | "PurePath" | "PurePosixPath" | "PosixPath");
            let joined = kind == "join" && {
                let func = dotted(&node.func);
                func.ends_with(".path.join") || matches!(func.as_ref(), "posixpath.join" | "join")
            };
            if let Some(first) = args.first()
                && (constructor
                    || joined
                    || matches!(kind, "str" | "fspath" | "abspath" | "realpath" | "dirname"))
            {
                let mut values = resolve(first, bindings, filename, source);
                if kind == "dirname" {
                    return parents(values, false);
                }
                if constructor || joined {
                    for tail in &args[1..] {
                        values = join_values(&values, &resolve(tail, bindings, filename, source));
                    }
                }
                return values;
            }
            if let Expr::Attribute(func) = &*node.func
                && matches!(
                    kind,
                    "resolve"
                        | "absolute"
                        | "expanduser"
                        | "joinpath"
                        | "with_name"
                        | "with_suffix"
                        | "glob"
                        | "rglob"
                )
            {
                let mut bases = resolve(&func.value, bindings, filename, source);
                if matches!(kind, "with_name" | "with_suffix") {
                    bases = parents(bases, false);
                }
                if matches!(kind, "glob" | "rglob") {
                    return bases
                        .into_iter()
                        .map(|base| format!("{}/**", base.trim_end_matches('/')))
                        .collect();
                }
                if matches!(kind, "joinpath" | "with_name" | "with_suffix") {
                    for arg in args {
                        let tails = if kind == "with_suffix" {
                            Set::default()
                        } else {
                            resolve(arg, bindings, filename, source)
                        };
                        bases = join_values(&bases, &tails);
                    }
                }
                return bases;
            }
            Set::default()
        }
        _ => Set::default(),
    }
}

fn parents(values: Set<String>, keep_glob: bool) -> Set<String> {
    values
        .into_iter()
        .map(|value| {
            if keep_glob && value.ends_with("/**") {
                value
            } else {
                dirname(&value).into()
            }
        })
        .collect()
}

pub struct References<'a> {
    pub found: Set<String>,
    path: &'a str,
    source: &'a str,
    filename: String,
    bindings: Bindings,
}

impl<'a> References<'a> {
    pub fn new(path: &'a str, source: &'a str) -> Self {
        Self {
            found: Set::default(),
            path,
            source,
            filename: format!("{REPOSITORY}/{path}"),
            bindings: Map::default(),
        }
    }

    fn record(&mut self, value: &str) {
        if value.is_empty() || value.contains(['\n', '\0']) {
            return;
        }
        if let Some(relative) = value
            .strip_prefix(REPOSITORY)
            .and_then(|value| value.strip_prefix('/'))
        {
            self.found.insert(relative.into());
        } else if value.starts_with("**/") {
            self.found.insert(value.into());
        } else if value != "**" && !value.starts_with('/') {
            self.found.insert(normalize(value));
            self.found
                .insert(normalize(&join(dirname(self.path), value)));
        }
    }

    pub fn assignment(&mut self, targets: &[Expr], value: Option<&Expr>) {
        if let Some(value) = value {
            self.visit_expr(value);
        }
        let mut resolved = None;
        for target in targets.iter().filter_map(name) {
            let paths = resolved.get_or_insert_with(|| {
                value.map_or_else(Set::default, |expr| {
                    resolve(expr, &self.bindings, &self.filename, self.source)
                })
            });
            self.bindings.insert(target.into(), paths.clone());
        }
    }

    fn scoped(&mut self, node: AnyNodeRef<'_>) {
        let outer = self.bindings.clone();
        node.visit_source_order(&mut Mask(&mut self.bindings));
        node.visit_source_order(self);
        self.bindings = outer;
    }

    fn branch(&mut self, test: &Expr, body: &[Stmt], tail: &[ruff_python_ast::ElifElseClause]) {
        let mut branches = Bindings::default();
        for (test, body) in std::iter::once((Some(test), body)).chain(
            tail.iter()
                .map(|clause| (clause.test.as_ref(), clause.body.as_slice())),
        ) {
            let Some(test) = test else {
                self.visit_body(body);
                break;
            };
            self.visit_expr(test);
            let initial = self.bindings.clone();
            self.visit_body(body);
            for (key, values) in std::mem::replace(&mut self.bindings, initial) {
                branches.entry(key).or_default().extend(values);
            }
        }
        for (key, values) in branches {
            self.bindings.entry(key).or_default().extend(values);
        }
    }
}

fn scope(node: AnyNodeRef<'_>) -> bool {
    matches!(
        node,
        AnyNodeRef::StmtFunctionDef(_) | AnyNodeRef::StmtClassDef(_) | AnyNodeRef::ExprLambda(_)
    )
}

struct Mask<'a>(&'a mut Bindings);

impl<'a> SourceOrderVisitor<'a> for Mask<'_> {
    fn enter_node(&mut self, node: AnyNodeRef<'a>) -> TraversalSignal {
        match node {
            AnyNodeRef::ExprName(node) if node.ctx == ExprContext::Store => {
                self.0.remove(node.id.as_str());
            }
            AnyNodeRef::Parameter(node) => {
                self.0.remove(node.name.as_str());
            }
            node if scope(node) => return TraversalSignal::Skip,
            _ => {}
        }
        TraversalSignal::Traverse
    }
}

impl<'a> SourceOrderVisitor<'a> for References<'_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Assign(node) => self.assignment(&node.targets, Some(&node.value)),
            Stmt::AnnAssign(node) => {
                self.assignment(std::slice::from_ref(&*node.target), node.value.as_deref())
            }
            Stmt::If(node) => self.branch(&node.test, &node.body, &node.elif_else_clauses),
            _ if scope(stmt.into()) => self.scoped(stmt.into()),
            _ => visit::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::StringLiteral(node) => self.record(node.value.to_str()),
            Expr::Lambda(_) => self.scoped(expr.into()),
            _ => {
                for value in resolve(expr, &self.bindings, &self.filename, self.source) {
                    self.record(&value);
                }
                if let Expr::FString(f) = expr {
                    for value in fstring_literals(&f.value, self.source) {
                        self.record(&value);
                    }
                }
                visit::walk_expr(self, expr);
            }
        }
    }

    fn visit_string_literal(&mut self, _: &'a ruff_python_ast::StringLiteral) {}

    fn visit_f_string(&mut self, f: &'a ruff_python_ast::FString) {
        visit_fstring_expressions(self, f);
    }

    fn enter_node(&mut self, node: AnyNodeRef<'a>) -> TraversalSignal {
        let mut pieces = FStringPieces::default();
        let format_spec = if let AnyNodeRef::ExprTString(template) = node {
            pieces.add_elements(template.value.elements(), self.source);
            false
        } else if let AnyNodeRef::InterpolatedElement(element) = node
            && let Some(spec) = &element.format_spec
        {
            pieces.add_elements(&spec.elements, self.source);
            true
        } else {
            return TraversalSignal::Traverse;
        };
        let pieces = pieces.finish();
        if format_spec && let Some(reference) = fstring_reference(&pieces) {
            self.record(&reference);
        }
        for piece in pieces {
            if let FStringPiece::Literal(text) = piece {
                self.record(&text);
            }
        }
        TraversalSignal::Traverse
    }
}
