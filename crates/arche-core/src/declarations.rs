//! Resolution of trait and field declarations into composed scopes with validity envelopes.
//! Inputs: `Context`, `&Program`; outputs: `Traits`, `BTreeMap<&str, Field>`, and pushed `Diagnostic`s.

use crate::ast::{FieldDecl, Ident, Item, Program, QuantityDecl, UnitExpr};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::models::FieldScope;
use crate::quantity::resolve_unit;
use crate::regime::{violation_error, ValidityEnvelope, Verdict};
use crate::scope::{Binding, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::type_defs::TypeDefs;
use crate::types::{Typing, ValueType};
use crate::units::Dimension;
use std::collections::{BTreeMap, BTreeSet};

/// A field with the quantities of its traits composed in.
pub struct Field {
    /// All declared quantities; incomplete if a trait is undefined.
    pub scope: Scope,
    pub envelope: ValidityEnvelope,
    /// Errors in the regimes that exist independently of any system.
    pub regime_errors: Vec<Diagnostic>,
    /// Indices of constraints already reported as `Violated` or `Undefined` on the standalone field.
    pub decided_errors: BTreeSet<usize>,
}

/// A quantity declaration with its type, or `None` if its unit is erroneous.
pub type Declared<'a> = (&'a Ident, Option<ValueType>);

/// The quantities of every trait by the trait's name, in declaration order and without repeated names.
pub type Traits<'a> = BTreeMap<&'a str, Vec<Declared<'a>>>;

/// Checks all traits and returns them by name; first definitions win.
pub fn resolve_traits<'a>(
    source: &str,
    program: &'a Program,
    types: &TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) -> Traits<'a> {
    let mut traits = Traits::new();
    for item in &program.items {
        if let Item::Trait(decl) = item {
            let quantities = declare(source, &decl.quantities, types, diagnostics);
            traits.entry(&decl.name.name).or_insert(quantities);
        }
    }
    traits
}

/// Checks all fields and returns them by name; first definitions win.
pub fn resolve_fields<'a>(
    context: Context,
    program: &'a Program,
    traits: &Traits,
    diagnostics: &mut Vec<Diagnostic>,
) -> BTreeMap<&'a str, Field> {
    let mut fields = BTreeMap::new();
    for item in &program.items {
        if let Item::Field(decl) = item {
            let field = compose(context, decl, traits, diagnostics);
            fields.entry(decl.name.name.as_str()).or_insert(field);
        }
    }
    fields
}

/// Returns the quantities of the trait that `target` refers to, or reports that it is not defined.
pub fn find_trait<'t, 'a>(
    traits: &'t Traits<'a>,
    target: &Ident,
    reference: &Ident,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<&'t [Declared<'a>]> {
    let quantities = traits.get(reference.name.as_str());
    if quantities.is_none() {
        let error = ArcheError::TraitMissing {
            target: target.name.clone(),
            missing_trait: reference.name.clone(),
        };
        diagnostics.push(Diagnostic::new(error, reference.span));
    }
    quantities.map(Vec::as_slice)
}

/// Reports every definition whose name was already defined earlier in `names`.
pub fn report_duplicates<'a>(
    category: &str,
    names: impl Iterator<Item = &'a Ident>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut first: BTreeMap<&str, Span> = BTreeMap::new();
    for ident in names {
        if let Some(&original) = first.get(ident.name.as_str()) {
            let error = ArcheError::DuplicateDefinition {
                name: ident.name.clone(),
                category: category.to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, ident.span).with_related(original));
        } else {
            first.insert(&ident.name, ident.span);
        }
    }
}

/// Resolves the dimension of a declared unit, or reports why it has none.
pub fn unit_dimension(
    source: &str,
    unit: &UnitExpr,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<Dimension> {
    match resolve_unit(source, unit) {
        Ok(quantity) => Some(quantity.dimension),
        Err(errors) => {
            diagnostics.extend(errors);
            None
        }
    }
}

/// The error for declaring `name` again with another type.
pub fn redeclaration(name: &str, expected: &ValueType, found: &ValueType) -> ArcheError {
    let operation = format!("declaration of {name}");
    Typing::from(expected).conflict(&operation, &Typing::from(found))
}

/// The error for a `name` that is not a known `expected`, such as a field or a port.
pub fn unresolved(name: &str, expected: &str) -> ArcheError {
    ArcheError::UnresolvedName {
        name: name.to_owned(),
        expected: expected.to_owned(),
    }
}

/// Resolves one declaration block, dropping repeated names after reporting them.
fn declare<'a>(
    source: &str,
    quantities: &'a [QuantityDecl],
    types: &TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<Declared<'a>> {
    report_duplicates("quantity", quantities.iter().map(|q| &q.name), diagnostics);
    let mut seen = BTreeMap::new();
    let mut declared = Vec::new();
    for quantity in quantities {
        let ty = ValueType::resolve(source, &quantity.ty, types, diagnostics);
        if seen.insert(&quantity.name.name, ()).is_none() {
            declared.push((&quantity.name, ty));
        }
    }
    declared
}

/// Composes a field's trait and local quantity declarations into a `FieldScope` without evaluating regimes.
pub(crate) fn compose_field_scope(
    source: &str,
    decl: &FieldDecl,
    traits: &Traits,
    types: &TypeDefs,
    diagnostics: &mut Vec<Diagnostic>,
) -> FieldScope {
    let mut scope = Scope {
        complete: true,
        ..Scope::default()
    };
    for reference in &decl.traits {
        let Some(quantities) = find_trait(traits, &decl.name, reference, diagnostics) else {
            scope.complete = false;
            continue;
        };
        for quantity in quantities {
            add(&mut scope, quantity, reference.span, diagnostics);
        }
    }
    for quantity in declare(source, &decl.quantities, types, diagnostics) {
        add(&mut scope, &quantity, quantity.0.span, diagnostics);
    }
    let envelope = ValidityEnvelope {
        constraints: decl.regimes.clone(),
    };
    FieldScope { scope, envelope }
}

fn compose(
    context: Context,
    decl: &FieldDecl,
    traits: &Traits,
    diagnostics: &mut Vec<Diagnostic>,
) -> Field {
    let FieldScope { scope, envelope } =
        compose_field_scope(context.source, decl, traits, context.types, diagnostics);
    let mut regime_errors = Vec::new();
    let mut decided_errors = BTreeSet::new();
    for (index, (constraint, verdict)) in envelope.evaluate(context, &scope).enumerate() {
        match verdict {
            Verdict::IllFormed(errors) => regime_errors.extend(errors),
            Verdict::Violated {
                reason,
                lhs_si,
                rhs_si,
                margin,
            } => {
                let error =
                    violation_error(context.source, constraint, reason, lhs_si, rhs_si, margin);
                regime_errors.push(Diagnostic::new(error, constraint.span));
                decided_errors.insert(index);
            }
            Verdict::Undefined(errors) => {
                regime_errors.extend(errors);
                decided_errors.insert(index);
            }
            Verdict::Satisfied | Verdict::Undecided { .. } | Verdict::Blocked => {}
        }
    }
    diagnostics.extend(regime_errors.iter().cloned());
    Field {
        scope,
        envelope,
        regime_errors,
        decided_errors,
    }
}

/// Adds a quantity to a field's scope; a conflict with an earlier declaration is reported at `at`.
fn add(scope: &mut Scope, (name, ty): &Declared, at: Span, diagnostics: &mut Vec<Diagnostic>) {
    let Some(symbol) = scope.symbols.get(&name.name).cloned() else {
        scope.declare(&name.name, ty.clone(), &[Binding::Symbolic], name.span);
        return;
    };
    match (&symbol.ty, ty) {
        (Some(expected), Some(found)) if expected != found => {
            let error = redeclaration(&name.name, expected, found);
            diagnostics.push(Diagnostic::new(error, at).with_related(symbol.span));
        }
        (None, Some(_)) => scope.declare(&name.name, ty.clone(), &[Binding::Symbolic], symbol.span),
        _ => {}
    }
}
