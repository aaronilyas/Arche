//! Program-wide registry of resolved fields, systems, networks, molecules, and closure AST nodes.
//! Inputs: `&str` source, `&Program`, `&Traits`, `&TypeDefs`, `&Functions`, resolved molecules; output: `ModelRegistry`.

use crate::ast::{ClosureExpr, ExprKind, Item, Program, SystemDecl};
use crate::atomic_mass::formula_molar_mass;
use crate::chem_valence::ResolvedMolecule;
use crate::declarations::{compose_field_scope, Traits};
use crate::geometry::Geometry;
use crate::infer::Inference;
pub use crate::models_chem::{MoleculeInfo, NetworkInfo};
use crate::models_chem::build_network_info;
use crate::regime::ValidityEnvelope;
use crate::scope::{Binding, Scope};
use crate::signature::{Context, Functions};
use crate::type_defs::TypeDefs;
use crate::type_table::{span_key, SpanKey, TypeTable};
use crate::types::{Typing, ValueType};
use std::collections::{BTreeMap, BTreeSet};

/// Composed quantity scope and validity envelope of a `field` before regime evaluation.
#[derive(Debug, Clone, Default)]
pub struct FieldScope {
    pub scope: Scope,
    pub envelope: ValidityEnvelope,
}

/// Static schema of one `system` declaration exposed to `fn` code.
#[derive(Debug, Clone)]
pub struct SystemInfo<'a> {
    pub decl: &'a SystemDecl,
    pub field_name: String,
    pub scope: Scope,
    pub eq_types: Vec<Option<ValueType>>,
}

/// All declarative models and closure ASTs visible to functions during checking and execution.
#[derive(Debug, Clone, Default)]
pub struct ModelRegistry<'a> {
    pub fields: BTreeMap<&'a str, FieldScope>,
    pub systems: BTreeMap<&'a str, SystemInfo<'a>>,
    pub networks: BTreeMap<&'a str, NetworkInfo<'a>>,
    pub molecules: BTreeMap<String, MoleculeInfo>,
    pub closures: BTreeMap<SpanKey, &'a ClosureExpr>,
    pub traits: BTreeSet<&'a str>,
    pub specs: BTreeSet<&'a str>,
}

impl<'a> ModelRegistry<'a> {
    /// Builds the model registry from declarations and function signatures, recording field/system/network expr types.
    pub fn build(
        source: &'a str,
        program: &'a Program,
        traits: &Traits<'a>,
        types: &'a TypeDefs,
        functions: &'a Functions<'a>,
        resolved_molecules: &BTreeMap<String, ResolvedMolecule>,
        expr_types: &mut TypeTable,
    ) -> Self {
        let mut reg = Self::default();
        let mut ignored = Vec::new();
        for item in &program.items {
            match item {
                Item::Field(decl) => {
                    reg.fields
                        .entry(decl.name.name.as_str())
                        .or_insert_with(|| compose_field_scope(source, decl, traits, types, &mut ignored));
                }
                Item::Trait(decl) => { reg.traits.insert(decl.name.name.as_str()); }
                Item::Spec(decl) => { reg.specs.insert(decl.name.name.as_str()); }
                _ => {}
            }
        }
        for (name, mol) in resolved_molecules {
            let molar_mass = mol.formula.as_ref().and_then(formula_molar_mass);
            reg.molecules.insert(
                name.clone(),
                MoleculeInfo { name: name.clone(), formula: mol.formula.clone(), charge: mol.charge, molar_mass },
            );
        }
        collect_program_closures(program, &mut reg.closures);
        let empty_models = Self::default();
        let empty_table = TypeTable::default();
        let base_ctx = Context {
            source,
            functions,
            types,
            expr_types: &empty_table,
            models: &empty_models,
        };
        for fscope in reg.fields.values() {
            for c in &fscope.envelope.constraints {
                let geom = Geometry::of_exprs(&[&c.lhs, &c.rhs], None, &fscope.scope, functions);
                Inference {
                    report_undeclared: false,
                    ..Inference::new(base_ctx, &fscope.scope, geom, &mut ignored).with_types(expr_types)
                }
                .comparison(c.op, &c.lhs, &c.rhs);
            }
        }
        for item in &program.items {
            match item {
                Item::System(sys) => {
                    reg.systems
                        .entry(sys.name.name.as_str())
                        .or_insert_with(|| build_system_info(base_ctx, sys, &reg.fields, expr_types));
                }
                Item::Network(net) => {
                    reg.networks
                        .entry(net.name.name.as_str())
                        .or_insert_with(|| build_network_info(base_ctx, net, resolved_molecules, expr_types));
                }
                _ => {}
            }
        }
        reg
    }

    /// Resolves a `fn ... in Target` clause to its `FieldScope` (accepting a `field` or a `system`'s field).
    pub fn resolve_fn_field(&self, name: &str) -> Option<(&str, &FieldScope)> {
        if let Some((k, f)) = self.fields.get_key_value(name) {
            return Some((*k, f));
        }
        let sys = self.systems.get(name)?;
        self.fields.get_key_value(sys.field_name.as_str()).map(|(k, f)| (*k, f))
    }
}

fn collect_program_closures<'a>(
    program: &'a Program,
    out: &mut BTreeMap<SpanKey, &'a ClosureExpr>,
) {
    let mut visit = |expr: &'a crate::ast::Expr| {
        if let ExprKind::Closure(cl) = &expr.kind {
            out.insert(span_key(expr.span), cl.as_ref());
        }
    };
    for item in &program.items {
        if let Item::Function(f) = item {
            f.body.walk(&mut visit, &mut |_| {});
            for c in &f.contracts {
                c.lhs.walk(&mut visit, &mut |_| {});
                c.rhs.walk(&mut visit, &mut |_| {});
            }
        }
    }
}

fn build_system_info<'a>(
    ctx: Context<'_>,
    sys: &'a SystemDecl,
    fields: &BTreeMap<&'a str, FieldScope>,
    expr_types: &mut TypeTable,
) -> SystemInfo<'a> {
    let mut scope = fields
        .get(sys.field.name.as_str())
        .map(|f| f.scope.clone())
        .unwrap_or_else(|| Scope { complete: true, ..Scope::default() });
    let mut ignored = Vec::new();
    for param in &sys.params {
        let field_ty = scope.symbols.get(&param.name.name).and_then(|s| s.ty.clone());
        let ann = param.ty.as_ref().and_then(|t| ValueType::resolve(ctx.source, t, ctx.types, &mut ignored));
        let declared = field_ty.or(ann);
        let resolved = if let Some(val) = &param.value {
            let geom = Geometry::of_exprs(&[val], declared.as_ref(), &scope, ctx.functions);
            let mut inf = Inference::new(ctx, &scope, geom, &mut ignored).with_types(expr_types);
            let expected = Typing::from(declared.as_ref());
            let inferred = inf.infer_expected(val, declared.as_ref().map(|_| &expected));
            let vt = declared.or_else(|| inferred.settled());
            if let Some(target) = &vt {
                inf.concretize(val, target);
            }
            vt
        } else {
            declared
        };
        if let Some(vt) = resolved {
            scope.declare(&param.name.name, Some(vt), &[Binding::Symbolic], param.name.span);
        }
    }
    let eq_types = sys
        .equations
        .iter()
        .map(|eq| {
            let geom = Geometry::of_exprs(&[&eq.lhs, &eq.rhs], None, &scope, ctx.functions);
            let mut inf = Inference::new(ctx, &scope, geom, &mut ignored).with_types(expr_types);
            let ty = inf.matching("=", &eq.lhs, &eq.rhs);
            let vt = ty.settled();
            if let Some(target) = &vt {
                inf.concretize(&eq.lhs, target);
                inf.concretize(&eq.rhs, target);
            }
            vt
        })
        .collect();
    SystemInfo { decl: sys, field_name: sys.field.name.clone(), scope, eq_types }
}
