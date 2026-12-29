//! Resolution of user-defined `struct` and `enum` declarations with duplicate and cycle checks.
//! Inputs: `&str` source, `&Program`; outputs: `TypeDefs` registry and pushed `Diagnostic`s.

use crate::ast::{EnumDecl, Ident, Item, Program, StructDecl};
use crate::declarations::report_duplicates;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::span::Span;
use crate::types::ValueType;
use std::collections::{BTreeMap, BTreeSet};

/// A resolved `struct` definition with its ordered field names and types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedStruct {
    pub name: String,
    pub fields: Vec<(String, Option<ValueType>)>,
    pub span: Span,
}

impl ResolvedStruct {
    pub fn field(&self, name: &str) -> Option<&Option<ValueType>> {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, ty)| ty)
    }
}

/// A resolved `enum` definition with its variants and payload types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEnum {
    pub name: String,
    pub variants: Vec<(String, Vec<Option<ValueType>>)>,
    pub span: Span,
}

impl ResolvedEnum {
    pub fn variant(&self, name: &str) -> Option<&[Option<ValueType>]> {
        self.variants
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, tys)| tys.as_slice())
    }
}

/// All user-defined `struct`/`enum` types plus declared `system`/`network`/`molecule` names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TypeDefs {
    pub structs: BTreeMap<String, ResolvedStruct>,
    pub enums: BTreeMap<String, ResolvedEnum>,
    pub systems: BTreeSet<String>,
    pub networks: BTreeSet<String>,
    pub molecules: BTreeSet<String>,
}

const RESERVED_TYPES: &[&str] = &["bool", "int", "rat", "complex", "List", "list"];

/// Resolves all `struct` and `enum` declarations in `program`.
pub fn resolve_types(
    source: &str,
    program: &Program,
    diagnostics: &mut Vec<Diagnostic>,
) -> TypeDefs {
    let mut defs = TypeDefs::default();
    let mut all_names: Vec<&Ident> = Vec::new();
    for item in &program.items {
        match item {
            Item::Struct(d) => {
                all_names.push(&d.name);
                check_reserved(&d.name, diagnostics);
                defs.structs.entry(d.name.name.clone()).or_insert_with(|| ResolvedStruct {
                    name: d.name.name.clone(),
                    fields: Vec::new(),
                    span: d.name.span,
                });
            }
            Item::Enum(d) => {
                all_names.push(&d.name);
                check_reserved(&d.name, diagnostics);
                if !defs.structs.contains_key(&d.name.name) {
                    defs.enums.entry(d.name.name.clone()).or_insert_with(|| ResolvedEnum {
                        name: d.name.name.clone(),
                        variants: Vec::new(),
                        span: d.name.span,
                    });
                }
            }
            Item::System(d) => { defs.systems.insert(d.name.name.clone()); }
            Item::Network(d) => { defs.networks.insert(d.name.name.clone()); }
            Item::Molecule(d) => { defs.molecules.insert(d.name.name.clone()); }
            _ => {}
        }
    }
    if all_names.is_empty() {
        return defs;
    }
    report_duplicates("type", all_names.into_iter(), diagnostics);

    // Resolve fields and variants using the shell registry so forward references work.
    let shell = defs.clone();
    let mut seen_structs = BTreeSet::new();
    let mut seen_enums = BTreeSet::new();
    for item in &program.items {
        match item {
            Item::Struct(d) => {
                let resolved = resolve_struct(source, d, &shell, diagnostics);
                if seen_structs.insert(d.name.name.clone()) {
                    defs.structs.insert(d.name.name.clone(), resolved);
                }
            }
            Item::Enum(d) => {
                let resolved = resolve_enum(source, d, &shell, diagnostics);
                if seen_enums.insert(d.name.name.clone()) && !defs.structs.contains_key(&d.name.name) {
                    defs.enums.insert(d.name.name.clone(), resolved);
                }
            }
            Item::System(d) => { defs.systems.insert(d.name.name.clone()); }
            Item::Network(d) => { defs.networks.insert(d.name.name.clone()); }
            Item::Molecule(d) => { defs.molecules.insert(d.name.name.clone()); }
            _ => {}
        }
    }
    report_type_cycles(&defs, diagnostics);
    defs
}

fn check_reserved(ident: &Ident, diagnostics: &mut Vec<Diagnostic>) {
    if RESERVED_TYPES.contains(&ident.name.as_str()) {
        let error = ArcheError::DuplicateDefinition {
            name: ident.name.clone(),
            category: "built-in type".to_owned(),
        };
        diagnostics.push(Diagnostic::new(error, ident.span));
    }
}

fn resolve_struct(
    source: &str,
    decl: &StructDecl,
    shell: &TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) -> ResolvedStruct {
    report_duplicates("field", decl.fields.iter().map(|f| &f.name), diagnostics);
    let mut seen = BTreeSet::new();
    let mut fields = Vec::new();
    for field in &decl.fields {
        let ty = ValueType::resolve(source, &field.ty, shell, diagnostics);
        if seen.insert(field.name.name.clone()) {
            fields.push((field.name.name.clone(), ty));
        }
    }
    ResolvedStruct {
        name: decl.name.name.clone(),
        fields,
        span: decl.name.span,
    }
}

fn resolve_enum(
    source: &str,
    decl: &EnumDecl,
    shell: &TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) -> ResolvedEnum {
    report_duplicates("variant", decl.variants.iter().map(|v| &v.name), diagnostics);
    let mut seen = BTreeSet::new();
    let mut variants = Vec::new();
    for variant in &decl.variants {
        let tys = variant
            .fields
            .iter()
            .map(|ty| ValueType::resolve(source, ty, shell, diagnostics))
            .collect();
        if seen.insert(variant.name.name.clone()) {
            variants.push((variant.name.name.clone(), tys));
        }
    }
    ResolvedEnum {
        name: decl.name.name.clone(),
        variants,
        span: decl.name.span,
    }
}

/// Rejects direct value cycles among structs/enums (indirection through `List<T>` is allowed).
fn report_type_cycles(defs: &TypeDefs, diagnostics: &mut Vec<Diagnostic>) {
    for (name, def) in &defs.structs {
        let mut stack = Vec::new();
        for (_, ty) in &def.fields {
            if let Some(ty) = ty {
                collect_direct_deps(ty, &mut stack);
            }
        }
        check_cycle(name, def.span, stack, defs, diagnostics);
    }
    for (name, def) in &defs.enums {
        let mut stack = Vec::new();
        for (_, tys) in &def.variants {
            for ty in tys.iter().flatten() {
                collect_direct_deps(ty, &mut stack);
            }
        }
        check_cycle(name, def.span, stack, defs, diagnostics);
    }
}

fn check_cycle<'a>(
    root: &str,
    span: Span,
    mut stack: Vec<&'a str>,
    defs: &'a TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut visited = BTreeSet::new();
    while let Some(dep) = stack.pop() {
        if dep == root {
            let error = ArcheError::InvalidExpression {
                expression: root.to_owned(),
                reason: "recursive type definition has infinite size; wrap recursive fields in `List<...>`".to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, span));
            return;
        }
        if !visited.insert(dep) {
            continue;
        }
        if let Some(s) = defs.structs.get(dep) {
            for (_, ty) in &s.fields {
                if let Some(ty) = ty {
                    collect_direct_deps(ty, &mut stack);
                }
            }
        } else if let Some(e) = defs.enums.get(dep) {
            for (_, tys) in &e.variants {
                for ty in tys.iter().flatten() {
                    collect_direct_deps(ty, &mut stack);
                }
            }
        }
    }
}

fn collect_direct_deps<'a>(ty: &'a ValueType, out: &mut Vec<&'a str>) {
    match ty {
        ValueType::Struct(name) | ValueType::Enum(name) => out.push(name.as_str()),
        ValueType::Tuple(items) => {
            for item in items {
                collect_direct_deps(item, out);
            }
        }
        _ => {}
    }
}
