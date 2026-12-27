//! Static IUPAC periodic table (118 elements) and deterministic nested chemical formula parser.
//! Inputs: element symbol `&str` or chemical formula `&str`; outputs: `Option<ElementInfo>`, `Result<BTreeMap<String, u32>, String>`.

use std::collections::BTreeMap;

/// Periodic-table metadata for one chemical element used in Lewis valence checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementInfo {
    pub symbol: &'static str,
    pub z: u8,
    pub period: u8,
    pub group: u8,
    pub valence_electrons: u8,
    pub max_shell: u8,
    pub is_main_group: bool,
}

/// Compact table `(symbol, z, period, group)` with `group == 0` for `f`-block lanthanides/actinides.
const TABLE: &[(&str, u8, u8, u8)] = &[
    // Period 1
    ("H", 1, 1, 1), ("He", 2, 1, 18),
    // Period 2
    ("Li", 3, 2, 1), ("Be", 4, 2, 2), ("B", 5, 2, 13), ("C", 6, 2, 14),
    ("N", 7, 2, 15), ("O", 8, 2, 16), ("F", 9, 2, 17), ("Ne", 10, 2, 18),
    // Period 3
    ("Na", 11, 3, 1), ("Mg", 12, 3, 2), ("Al", 13, 3, 13), ("Si", 14, 3, 14),
    ("P", 15, 3, 15), ("S", 16, 3, 16), ("Cl", 17, 3, 17), ("Ar", 18, 3, 18),
    // Period 4
    ("K", 19, 4, 1), ("Ca", 20, 4, 2), ("Sc", 21, 4, 3), ("Ti", 22, 4, 4),
    ("V", 23, 4, 5), ("Cr", 24, 4, 6), ("Mn", 25, 4, 7), ("Fe", 26, 4, 8),
    ("Co", 27, 4, 9), ("Ni", 28, 4, 10), ("Cu", 29, 4, 11), ("Zn", 30, 4, 12),
    ("Ga", 31, 4, 13), ("Ge", 32, 4, 14), ("As", 33, 4, 15), ("Se", 34, 4, 16),
    ("Br", 35, 4, 17), ("Kr", 36, 4, 18),
    // Period 5
    ("Rb", 37, 5, 1), ("Sr", 38, 5, 2), ("Y", 39, 5, 3), ("Zr", 40, 5, 4),
    ("Nb", 41, 5, 5), ("Mo", 42, 5, 6), ("Tc", 43, 5, 7), ("Ru", 44, 5, 8),
    ("Rh", 45, 5, 9), ("Pd", 46, 5, 10), ("Ag", 47, 5, 11), ("Cd", 48, 5, 12),
    ("In", 49, 5, 13), ("Sn", 50, 5, 14), ("Sb", 51, 5, 15), ("Te", 52, 5, 16),
    ("I", 53, 5, 17), ("Xe", 54, 5, 18),
    // Period 6 (Cs, Ba, La..Lu f-block, Hf..Hg d-block, Tl..Rn main group)
    ("Cs", 55, 6, 1), ("Ba", 56, 6, 2),
    ("La", 57, 6, 0), ("Ce", 58, 6, 0), ("Pr", 59, 6, 0), ("Nd", 60, 6, 0),
    ("Pm", 61, 6, 0), ("Sm", 62, 6, 0), ("Eu", 63, 6, 0), ("Gd", 64, 6, 0),
    ("Tb", 65, 6, 0), ("Dy", 66, 6, 0), ("Ho", 67, 6, 0), ("Er", 68, 6, 0),
    ("Tm", 69, 6, 0), ("Yb", 70, 6, 0), ("Lu", 71, 6, 0),
    ("Hf", 72, 6, 4), ("Ta", 73, 6, 5), ("W", 74, 6, 6), ("Re", 75, 6, 7),
    ("Os", 76, 6, 8), ("Ir", 77, 6, 9), ("Pt", 78, 6, 10), ("Au", 79, 6, 11),
    ("Hg", 80, 6, 12),
    ("Tl", 81, 6, 13), ("Pb", 82, 6, 14), ("Bi", 83, 6, 15), ("Po", 84, 6, 16),
    ("At", 85, 6, 17), ("Rn", 86, 6, 18),
    // Period 7 (Fr, Ra, Ac..Lr f-block, Rf..Cn d-block, Nh..Og main group)
    ("Fr", 87, 7, 1), ("Ra", 88, 7, 2),
    ("Ac", 89, 7, 0), ("Th", 90, 7, 0), ("Pa", 91, 7, 0), ("U", 92, 7, 0),
    ("Np", 93, 7, 0), ("Pu", 94, 7, 0), ("Am", 95, 7, 0), ("Cm", 96, 7, 0),
    ("Bk", 97, 7, 0), ("Cf", 98, 7, 0), ("Es", 99, 7, 0), ("Fm", 100, 7, 0),
    ("Md", 101, 7, 0), ("No", 102, 7, 0), ("Lr", 103, 7, 0),
    ("Rf", 104, 7, 4), ("Db", 105, 7, 5), ("Sg", 106, 7, 6), ("Bh", 107, 7, 7),
    ("Hs", 108, 7, 8), ("Mt", 109, 7, 9), ("Ds", 110, 7, 10), ("Rg", 111, 7, 11),
    ("Cn", 112, 7, 12),
    ("Nh", 113, 7, 13), ("Fl", 114, 7, 14), ("Mc", 115, 7, 15), ("Lv", 116, 7, 16),
    ("Ts", 117, 7, 17), ("Og", 118, 7, 18),
];

/// Looks up an IUPAC element symbol (`H`..`Og`), deriving main-group valence and shell cap.
pub fn lookup_element(symbol: &str) -> Option<ElementInfo> {
    let &(symbol, z, period, group) = TABLE.iter().find(|row| row.0 == symbol)?;
    let is_main_group = matches!(group, 1 | 2 | 13..=18);
    let valence_electrons = match group {
        1 => 1,
        2 => 2,
        13..=17 => group - 10,
        18 if period == 1 => 2, // Helium has 2 valence electrons, not 8.
        18 => 8,
        _ => 0,
    };
    let max_shell = if !is_main_group {
        0
    } else {
        match period {
            1 => 2,
            2 => 8,
            3 | 4 => 12,
            _ => 14,
        }
    };
    Some(ElementInfo {
        symbol,
        z,
        period,
        group,
        valence_electrons,
        max_shell,
        is_main_group,
    })
}

const MAX_PAREN_DEPTH: usize = 32;

/// Parses a chemical formula (e.g. `Ca(OH)2`, `Mg3(PO4)2`, `Al2(SO4)3`) into exact element counts.
pub fn parse_formula_str(raw: &str) -> Result<BTreeMap<String, u32>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("chemical formula cannot be empty".to_owned());
    }
    let mut parser = FormulaParser {
        bytes: trimmed.as_bytes(),
        pos: 0,
    };
    let counts = parser.parse_group(0)?;
    if parser.pos != parser.bytes.len() {
        let ch = trimmed[parser.pos..].chars().next().unwrap_or('?');
        return Err(format!("unexpected character `{ch}` in chemical formula"));
    }
    Ok(counts)
}

struct FormulaParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl FormulaParser<'_> {
    fn parse_group(&mut self, depth: usize) -> Result<BTreeMap<String, u32>, String> {
        if depth > MAX_PAREN_DEPTH {
            return Err("parenthesis nesting in chemical formula is too deep".to_owned());
        }
        let mut counts = BTreeMap::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b')' {
                break;
            }
            if b == b'(' {
                self.pos += 1;
                let inner = self.parse_group(depth + 1)?;
                if self.bytes.get(self.pos) != Some(&b')') {
                    return Err("unclosed `(` in chemical formula".to_owned());
                }
                self.pos += 1;
                let mult = self.parse_count()?;
                add_scaled(&mut counts, &inner, mult)?;
            } else if b.is_ascii_uppercase() {
                let sym = self.parse_element()?;
                let mult = self.parse_count()?;
                let entry = counts.entry(sym.to_owned()).or_insert(0);
                *entry = entry
                    .checked_add(mult)
                    .ok_or_else(|| "element count overflow in chemical formula".to_owned())?;
            } else {
                let ch = std::str::from_utf8(&self.bytes[self.pos..])
                    .ok()
                    .and_then(|s| s.chars().next())
                    .unwrap_or('?');
                return Err(format!("unexpected character `{ch}` in chemical formula"));
            }
        }
        if counts.is_empty() {
            return Err("empty group in chemical formula".to_owned());
        }
        Ok(counts)
    }

    fn parse_element(&mut self) -> Result<&'static str, String> {
        let start = self.pos;
        self.pos += 1;
        if self.bytes.get(self.pos).is_some_and(u8::is_ascii_lowercase) {
            self.pos += 1;
        }
        let token = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in chemical formula".to_owned())?;
        lookup_element(token)
            .map(|info| info.symbol)
            .ok_or_else(|| format!("unknown chemical element `{token}`"))
    }

    fn parse_count(&mut self) -> Result<u32, String> {
        let start = self.pos;
        let mut value: u32 = 0;
        while let Some(&b) = self.bytes.get(self.pos) {
            if !b.is_ascii_digit() {
                break;
            }
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(u32::from(b - b'0')))
                .ok_or_else(|| "subscript count overflow in chemical formula".to_owned())?;
            self.pos += 1;
        }
        if self.pos == start {
            return Ok(1);
        }
        if value == 0 {
            return Err("element subscript must be at least 1".to_owned());
        }
        Ok(value)
    }
}

fn add_scaled(
    target: &mut BTreeMap<String, u32>,
    source: &BTreeMap<String, u32>,
    mult: u32,
) -> Result<(), String> {
    for (elem, &count) in source {
        let scaled = count
            .checked_mul(mult)
            .ok_or_else(|| "element count overflow in chemical formula".to_owned())?;
        let entry = target.entry(elem.clone()).or_insert(0);
        *entry = entry
            .checked_add(scaled)
            .ok_or_else(|| "element count overflow in chemical formula".to_owned())?;
    }
    Ok(())
}

/// Sums atomic numbers `sum(count_i * Z_i)` across a parsed chemical formula (upper bound on positive ionic charge).
pub fn total_protons(formula: &BTreeMap<String, u32>) -> u64 {
    formula.iter().fold(0u64, |acc, (sym, &count)| {
        let z = lookup_element(sym).map_or(0u64, |info| u64::from(info.z));
        acc.saturating_add(u64::from(count).saturating_mul(z))
    })
}
