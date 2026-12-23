//! Tests of `import`: search order, deduplication, cycles, and the locations of errors in modules.
//! Inputs: module trees written to temporary directories; outputs: assertions on `VerificationReport`s.

use arche_core::{
    verify_file, verify_source, verify_source_with_paths, ArcheError, Status, VerificationReport,
};
use std::fs;
use std::path::PathBuf;

/// A directory of `.arc` files that is removed at the end of a test.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str, files: &[(&str, &str)]) -> Self {
        let root = std::env::temp_dir().join(format!("arche-{name}-{}", std::process::id()));
        for (path, text) in files {
            let path = root.join(path);
            fs::create_dir_all(path.parent().expect("files lie in the tree")).expect("mkdir");
            fs::write(path, text).expect("write");
        }
        Self(root)
    }

    fn roots(&self, names: &[&str]) -> Vec<PathBuf> {
        names.iter().map(|name| self.0.join(name)).collect()
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn import_failure(report: &VerificationReport) -> &str {
    assert_eq!(report.status, Status::Rejected);
    match &report.diagnostics[0].error {
        ArcheError::ImportFailed { reason, .. } => reason,
        other => panic!("expected ImportFailed, got {other:?}"),
    }
}

#[test]
fn modules_are_found_in_order_and_loaded_once() {
    let tree = Tree::new(
        "diamond",
        &[
            ("first/base/len.arc", "trait HasLength { L: m; }"),
            ("second/base/len.arc", "trait Shadowed { }"),
            // Both sides of a diamond import `base::len`.
            (
                "second/left.arc",
                "import base::len;\nfn twice(x: m) -> m { 2 * x }",
            ),
            (
                "second/right.arc",
                "import base::len;\nfield Rod : HasLength { regime: L > 1 nm; }",
            ),
        ],
    );
    let source = "import left;\nimport right;\nimport base::len;
system Bar : Rod { params: a = 1 m, L = twice(a); }";
    let report = verify_source_with_paths(source, &tree.roots(&["first", "second"]));
    assert_eq!(report.status, Status::Verified, "{report:#?}");
    assert_eq!(report.system_equations[0].bindings["L"].value, 2.0);
    // With the roots swapped, the other `base::len` lacks the trait.
    let report = verify_source_with_paths(source, &tree.roots(&["second", "first"]));
    assert_eq!(report.diagnostics[0].error.code(), "E0003");
}

#[test]
fn circular_and_unresolvable_imports_are_rejected() {
    let tree = Tree::new(
        "cycle",
        &[
            ("a.arc", "import b;"),
            ("b.arc", "\nimport a;"),
            ("main.arc", "import back;"),
            ("back.arc", "import main;"),
        ],
    );
    let roots = tree.roots(&[""]);
    let report = verify_source_with_paths("// main\nimport a;", &roots);
    assert_eq!(import_failure(&report), "circular import a -> b -> a");
    let diagnostic = &report.diagnostics[0];
    assert_eq!(diagnostic.span.start.line, 2);
    let origin = diagnostic.origin.as_ref().expect("the error is in `b`");
    assert_eq!((origin.module.as_str(), origin.span.start.line), ("b", 2));

    // A file is part of the cycle that it closes.
    let report = verify_file(&tree.0.join("main.arc"), &roots);
    assert!(import_failure(&report).starts_with("circular import"));

    let missing = verify_source_with_paths("import a::zzz;", &roots);
    assert!(import_failure(&missing).contains("a/zzz.arc"));
    assert!(import_failure(&verify_source("import a;")).contains("no search paths"));
    let unreadable = verify_file(&tree.0.join("none.arc"), &roots);
    assert!(import_failure(&unreadable).contains("cannot read"));
}

#[test]
fn spans_stay_exact_in_the_main_file_and_lead_to_errors_in_modules() {
    let module =
        "// µ\nfield Rod { L: m; regime: L > 1 m; }\nsystem Bad : Rod { params: L = 1 s; }";
    let tree = Tree::new("spans", &[("rods.arc", module)]);
    let source = "import rods;\nsystem Short : Rod { params: L = 1 nm; }";
    let report = verify_source_with_paths(source, &tree.roots(&[""]));
    let [inner, violation] = report.diagnostics.as_slice() else {
        panic!("expected two errors, got {:#?}", report.diagnostics);
    };
    assert_eq!(inner.error.code(), "E0002");
    assert_eq!(inner.span.slice(source), "import rods");
    let origin = inner.origin.as_ref().expect("the error is in the module");
    assert_eq!(origin.span.slice(module), "1 s");
    assert_eq!((origin.span.start.line, origin.span.start.column), (3, 32));

    assert_eq!(violation.error.code(), "E0004");
    assert_eq!(violation.origin, None);
    assert_eq!(violation.span.slice(source), "L = 1 nm");
    // The violated regime is in the module, too.
    assert_eq!(violation.related, Some(inner.span));
}

#[test]
fn imported_diagram_wires_are_exported_with_main_spans() {
    let module = "diagram Sub {
        node a (out: A);
        node b (in: A);
        wire a.out -> b.in;
    }";
    let tree = Tree::new("wires", &[("sub.arc", module)]);
    let source = "import sub;\n";
    let report = verify_source_with_paths(source, &tree.roots(&[""]));
    assert_eq!(report.status, Status::Verified, "{report:#?}");
    assert_eq!(report.diagram_wires.len(), 1);
    assert_eq!(report.diagram_wires[0].diagram, "Sub");
    assert_eq!(report.diagram_wires[0].sources, ["a.out"]);
    assert_eq!(report.diagram_wires[0].targets, ["b.in"]);
    assert_eq!(report.diagram_wires[0].span.slice(source), "import sub");
}
