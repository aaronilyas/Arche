//! Resolution of trait and field declarations into composed scopes with validity envelopes.
//! Inputs: `&str` source, `&Program`; outputs: `BTreeMap<&str, Field>` and pushed `Diagnostic`s.

use crate::ast::{FieldDecl, Ident, Item, Program, QuantityDecl, UnitExpr};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::quantity::resolve_unit;
use crate::regime::{ValidityEnvelope, Verdict};
use crate::scope::{Binding, Scope, Symbol};
use crate::span::Span;
use crate::units::Dimension;
use std::collections::BTreeMap;

/// A field with the quantities of its traits composed in.
pub struct Field {
    /// All declared quantities; incomplete if a trait is undefined.
    pub scope: Scope,
    pub envelope: ValidityEnvelope,
    /// Errors in the regimes that exist independently of any system.
    pub regime_errors: Vec<Diagnostic>,
}

/// A quantity declaration with its dimension, or `None` if its unit is erroneous.
type Declared<'a> = (&'a Ident, Option<Dimension>);

/// Checks all traits and fields and returns the fields by name; first definitions win.
pub fn resolve_fields<'a>(
    source: &str,
    program: &'a Program,
    diagnostics: &mut Vec<Diagnostic>,
) -> BTreeMap<&'a str, Field> {
    let mut traits: BTreeMap<&str, Vec<Declared>> = BTreeMap::new();
    for item in &program.items {
        if let Item::Trait(decl) = item {
            let quantities = declare(source, &decl.quantities, diagnostics);
            traits.entry(&decl.name.name).or_insert(quantities);
        }
    }
    let mut fields = BTreeMap::new();
    for item in &program.items {
        if let Item::Field(decl) = item {
            let field = compose(source, decl, &traits, diagnostics);
            fields.entry(decl.name.name.as_str()).or_insert(field);
        }
    }
    fields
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

/// The error for declaring `name` again with another dimension.
pub fn redeclaration(name: &str, expected: Dimension, found: Dimension) -> ArcheError {
    ArcheError::UnitMismatch {
        operation: format!("declaration of {name}"),
        expected,
        found,
    }
}

/// Resolves one declaration block, dropping repeated names after reporting them.
fn declare<'a>(
    source: &str,
    quantities: &'a [QuantityDecl],
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<Declared<'a>> {
    report_duplicates("quantity", quantities.iter().map(|q| &q.name), diagnostics);
    let mut seen = BTreeMap::new();
    let mut declared = Vec::new();
    for quantity in quantities {
        let dimension = unit_dimension(source, &quantity.unit, diagnostics);
        if seen.insert(&quantity.name.name, ()).is_none() {
            declared.push((&quantity.name, dimension));
        }
    }
    declared
}

fn compose(
    source: &str,
    decl: &FieldDecl,
    traits: &BTreeMap<&str, Vec<Declared>>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Field {
    let mut scope = Scope {
        complete: true,
        ..Scope::default()
    };
    for reference in &decl.traits {
        let Some(quantities) = traits.get(reference.name.as_str()) else {
            scope.complete = false;
            let error = ArcheError::TraitMissing {
                target: decl.name.name.clone(),
                missing_trait: reference.name.clone(),
            };
            diagnostics.push(Diagnostic::new(error, reference.span));
            continue;
        };
        for quantity in quantities {
            add(&mut scope, quantity, reference.span, diagnostics);
        }
    }
    for quantity in declare(source, &decl.quantities, diagnostics) {
        add(&mut scope, &quantity, quantity.0.span, diagnostics);
    }

    let envelope = ValidityEnvelope {
        constraints: decl.regimes.clone(),
    };
    let regime_errors: Vec<_> = envelope
        .evaluate(source, &scope)
        .filter_map(|(_, verdict)| match verdict {
            Verdict::IllFormed(errors) => Some(errors),
            _ => None,
        })
        .flatten()
        .collect();
    diagnostics.extend(regime_errors.iter().cloned());
    Field {
        scope,
        envelope,
        regime_errors,
    }
}

/// Adds a quantity to a field's scope; a conflict with an earlier declaration is reported at `at`.
fn add(
    scope: &mut Scope,
    (name, dimension): &Declared,
    at: Span,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let symbol = scope.symbols.entry(name.name.clone()).or_insert(Symbol {
        dimension: *dimension,
        binding: Binding::Symbolic,
        span: name.span,
    });
    match (symbol.dimension, *dimension) {
        (Some(expected), Some(found)) if expected != found => {
            let error = redeclaration(&name.name, expected, found);
            diagnostics.push(Diagnostic::new(error, at).with_related(symbol.span));
        }
        (None, Some(_)) => symbol.dimension = *dimension,
        _ => {}
    }
}
