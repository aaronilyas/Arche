//! Module resolution: `import a::b;` loads `<root>/a/b.arc` from the first search root that has it.
//! Inputs: `&str` source, optional main file `&Path`, `&[PathBuf]` search roots; outputs: `Resolved` program and `SourceMap`.

use crate::ast::{ImportDecl, Item, Program};
use crate::diagnostic::{Diagnostic, Origin};
use crate::error::ArcheError;
use crate::parser::parse_from;
use crate::span::{Position, Span};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// A program together with everything it imports.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// The main source followed by the sources of all modules, so that any span can be sliced from it.
    pub source: String,
    /// The items of the main file, then those of the modules in the order in which they were loaded.
    pub program: Program,
    /// Syntax and import errors, by location in `source`.
    pub diagnostics: Vec<Diagnostic>,
    pub map: SourceMap,
}

/// Tells which file a location in `Resolved::source` belongs to.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceMap {
    /// Length of the main source. Its end belongs to the main file.
    main: usize,
    modules: Vec<Module>,
}

#[derive(Debug, Clone, PartialEq)]
struct Module {
    name: String,
    /// Where the module's source starts.
    base: usize,
    /// The import in the main file that directly or indirectly loaded the module.
    import: Span,
}

struct Resolver<'a> {
    search_paths: &'a [PathBuf],
    resolved: Resolved,
    /// Files that have been or are being loaded, by canonical path.
    loaded: BTreeSet<PathBuf>,
    /// The files being loaded, outermost first, with their names.
    active: Vec<(PathBuf, String)>,
}

/// Two independently parsed programs (`candidate` at byte `0..main_len`, `spec` after) plus their imports.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPair {
    pub source: String,
    pub candidate: Program,
    pub spec: Program,
    pub candidate_diagnostics: Vec<Diagnostic>,
    pub spec_diagnostics: Vec<Diagnostic>,
    pub map: SourceMap,
}

/// Parses `candidate_src` and `spec_src` completely separately so candidate syntax errors cannot
/// corrupt the spec, while keeping `candidate_src` at byte `0..candidate_src.len()` for exact spans.
pub fn resolve_pair(candidate_src: &str, spec_src: &str, search_paths: &[PathBuf]) -> ResolvedPair {
    let cand_parsed = parse_from(candidate_src, 0);
    let cand_imports = imports(&cand_parsed.program);
    let fallback_span = cand_parsed
        .program
        .items
        .iter()
        .find_map(|i| match i { Item::Implements(imp) => Some(imp.span), _ => None })
        .unwrap_or(Span { start: Position::START, end: Position::START });

    let mut combined = String::with_capacity(candidate_src.len() + spec_src.len() + 1);
    combined.push_str(candidate_src);
    combined.push('\n');
    let spec_base = combined.len();
    combined.push_str(spec_src);

    let spec_parsed = parse_from(&combined, spec_base);
    let spec_imports = imports(&spec_parsed.program);
    let mut resolver = Resolver {
        search_paths,
        resolved: Resolved {
            source: combined,
            program: Program { items: Vec::new() },
            diagnostics: Vec::new(),
            map: SourceMap {
                main: candidate_src.len(),
                modules: vec![Module { name: "<spec>".to_owned(), base: spec_base, import: fallback_span }],
            },
        },
        loaded: BTreeSet::new(),
        active: Vec::new(),
    };
    for imp in &spec_imports { resolver.load(imp, fallback_span); }
    let mut spec_diagnostics = spec_parsed.diagnostics;
    spec_diagnostics.extend(std::mem::take(&mut resolver.resolved.diagnostics));
    spec_diagnostics.sort_by_key(|d| d.span.start.offset);
    let mut spec_program = spec_parsed.program;
    spec_program.items.extend(std::mem::take(&mut resolver.resolved.program.items));

    for imp in &cand_imports { resolver.load(imp, imp.span); }
    let mut candidate_diagnostics = cand_parsed.diagnostics;
    candidate_diagnostics.extend(std::mem::take(&mut resolver.resolved.diagnostics));
    candidate_diagnostics.sort_by_key(|d| d.span.start.offset);
    let mut candidate_program = cand_parsed.program;
    candidate_program.items.extend(std::mem::take(&mut resolver.resolved.program.items));

    ResolvedPair {
        source: resolver.resolved.source,
        candidate: candidate_program,
        spec: spec_program,
        candidate_diagnostics,
        spec_diagnostics,
        map: resolver.resolved.map,
    }
}

/// Parses `source` and loads its imports; every module is loaded once, however often it is imported.
/// `file` is where `source` comes from, if known, so that modules importing it are found to be circular.
pub fn resolve(source: &str, file: Option<&Path>, search_paths: &[PathBuf]) -> Resolved {
    let parsed = parse_from(source, 0);
    let imports = imports(&parsed.program);
    if imports.is_empty() {
        let mut diagnostics = parsed.diagnostics;
        if diagnostics.len() > 1 { diagnostics.sort_by_key(|d| d.span.start.offset); }
        return Resolved { source: source.to_owned(), program: parsed.program, diagnostics, map: SourceMap { main: source.len(), modules: Vec::new() } };
    }
    let mut resolver = Resolver {
        search_paths,
        resolved: Resolved {
            source: source.to_owned(),
            program: parsed.program,
            diagnostics: parsed.diagnostics,
            map: SourceMap {
                main: source.len(),
                modules: Vec::new(),
            },
        },
        loaded: BTreeSet::new(),
        active: Vec::new(),
    };
    if let Some(path) = file.and_then(|file| fs::canonicalize(file).ok()) {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        resolver.active.push((path.clone(), name.into_owned()));
        resolver.loaded.insert(path);
    }
    for import in &imports {
        resolver.load(import, import.span);
    }
    let mut resolved = resolver.resolved;
    resolved.diagnostics.sort_by_key(|d| d.span.start.offset);
    resolved
}

impl Resolver<'_> {
    /// Loads the module named by `import`, on behalf of the import at `root` in the main file.
    fn load(&mut self, import: &ImportDecl, root: Span) {
        let name = import.module();
        let path = match self.find(import) {
            Ok(path) => path,
            Err(reason) => return self.fail(import, reason),
        };
        if let Some(start) = self.active.iter().position(|(active, _)| *active == path) {
            let cycle = self.active.iter().skip(start);
            let mut names: Vec<_> = cycle.map(|(_, name)| name.as_str()).collect();
            names.push(&name);
            let reason = format!("circular import {}", names.join(" -> "));
            return self.fail(import, reason);
        }
        if self.loaded.contains(&path) {
            return;
        }
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => return self.fail(import, format!("cannot read the module: {error}")),
        };
        self.loaded.insert(path.clone());

        let resolved = &mut self.resolved;
        resolved.source.push('\n');
        let base = resolved.source.len();
        resolved.source.push_str(&text);
        resolved.map.modules.push(Module {
            name: name.clone(),
            base,
            import: root,
        });
        let parsed = parse_from(&resolved.source, base);
        resolved.diagnostics.extend(parsed.diagnostics);
        let nested = imports(&parsed.program);
        resolved.program.items.extend(parsed.program.items);

        self.active.push((path, name));
        for import in &nested {
            self.load(import, root);
        }
        self.active.pop();
    }

    /// The canonical path of a module. Names are identifiers, so they cannot lead out of the search roots.
    fn find(&self, import: &ImportDecl) -> Result<PathBuf, String> {
        if self.search_paths.is_empty() {
            return Err("no search paths were given to find modules in".to_owned());
        }
        let mut relative = PathBuf::new();
        for ident in &import.path {
            relative.push(&ident.name);
        }
        relative.set_extension("arc");
        let mut candidates = self.search_paths.iter().map(|root| root.join(&relative));
        let found = candidates.find(|path| path.is_file()).ok_or_else(|| {
            let count = self.search_paths.len();
            let file = relative.display();
            format!("no file `{file}` in any of the {count} search path(s)")
        })?;
        fs::canonicalize(&found).map_err(|error| format!("cannot read the module: {error}"))
    }

    fn fail(&mut self, import: &ImportDecl, reason: String) {
        let module = import.module();
        let error = ArcheError::ImportFailed { module, reason };
        let diagnostic = Diagnostic::new(error, import.span);
        self.resolved.diagnostics.push(diagnostic);
    }
}

impl SourceMap {
    /// Byte length of the main source file before any appended imported modules.
    pub const fn main_len(&self) -> usize { self.main }

    /// Returns whether no external modules or specs were appended beyond the main source.
    pub const fn is_single_file(&self) -> bool { self.modules.is_empty() }

    /// Returns whether `span` resides inside the main source file (not an imported module or locked spec).
    pub const fn is_in_main(&self, span: Span) -> bool { span.start.offset <= self.main }

    /// Replaces a location in a module by the import in the main file that led to it.
    pub fn in_main(&self, span: Span) -> Span { self.module(span).map_or(span, |module| module.import) }

    /// Moves a diagnostic into the main file, keeping the actual location as its origin.
    pub fn relocate(&self, mut diagnostic: Diagnostic) -> Diagnostic {
        diagnostic.related = diagnostic.related.map(|related| self.in_main(related));
        if let Some(module) = self.module(diagnostic.span) {
            diagnostic.origin = Some(Origin {
                module: module.name.clone(),
                span: module.local(diagnostic.span),
            });
            diagnostic.span = module.import;
            if let ArcheError::SyntaxError { span, .. } = &mut diagnostic.error {
                *span = Some((module.import.start.offset, module.import.end.offset));
            }
        }
        diagnostic
    }

    fn module(&self, span: Span) -> Option<&Module> {
        if span.start.offset <= self.main {
            return None;
        }
        let mut modules = self.modules.iter().rev();
        modules.find(|module| module.base <= span.start.offset)
    }
}

impl Module {
    /// The parser counts lines and columns from the start of the module, but not offsets.
    const fn local(&self, span: Span) -> Span {
        const fn shift(position: Position, base: usize) -> Position {
            Position {
                offset: position.offset.saturating_sub(base),
                ..position
            }
        }
        Span {
            start: shift(span.start, self.base),
            end: shift(span.end, self.base),
        }
    }
}

fn imports(program: &Program) -> Vec<ImportDecl> {
    let import = |item: &Item| match item {
        Item::Import(import) => Some(import.clone()),
        _ => None,
    };
    program.items.iter().filter_map(import).collect()
}
