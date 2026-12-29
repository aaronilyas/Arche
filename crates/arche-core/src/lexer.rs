//! Lexer: turns `.arc` source into positioned tokens, dropping whitespace and comments.
//! Input: `&str`; outputs: `Lexed` (`Vec<Token>` plus an end-of-input `Token`) and comment-style `Diagnostic`s.

use crate::diagnostic::Diagnostic;
use crate::span::{Position, Span};
use logos::Logos;

/// Token classes. Text is not stored; slice the source with the token's span.
#[derive(Logos, Debug, Clone, Copy, PartialEq, Eq)]
#[logos(skip r"[\s\u{FEFF}]+")]
#[logos(skip(r"//[^\n]*", allow_greedy = true))]
pub(crate) enum TokenKind {
    #[token("trait")]
    Trait,
    #[token("field")]
    Field,
    #[token("system")]
    System,
    #[token("diagram")]
    Diagram,
    /// XID identifier, minus U+00B7 `·` so that `N·m` is reported instead of read as one name.
    #[regex(r"[\p{XID_Start}_][\p{XID_Continue}--\u{B7}]*")]
    Ident,
    #[regex(r"[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?")]
    Number,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("[")]
    LBracket,
    #[token("]")]
    RBracket,
    #[token(":")]
    Colon,
    #[token("::")]
    ColonColon,
    #[token(";")]
    Semi,
    #[token(",")]
    Comma,
    #[token(".")]
    Dot,
    #[token("..")]
    DotDot,
    #[token("->")]
    Arrow,
    #[token("=>")]
    FatArrow,
    #[token("<->")]
    BiArrow,
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("/")]
    Slash,
    #[token("%")]
    Percent,
    #[token("+=")]
    PlusEq,
    #[token("-=")]
    MinusEq,
    #[token("*=")]
    StarEq,
    #[token("/=")]
    SlashEq,
    #[token("%=")]
    PercentEq,
    #[token("^")]
    Caret,
    #[token("=")]
    Assign,
    #[token("==")]
    EqEq,
    #[token("!=")]
    NotEq,
    #[token("<")]
    Lt,
    #[token("<=")]
    Le,
    #[token(">")]
    Gt,
    #[token(">=")]
    Ge,
    #[token("&&")]
    AndAnd,
    #[token("||")]
    OrOr,
    #[token("|")]
    Pipe,
    #[token("!")]
    Bang,
    /// `# ...` or `/* ... */`: reported once by `tokenize` and dropped, never seen by the parser.
    #[regex(r"#[^\n]*", allow_greedy = true)]
    #[token("/*", block_comment)]
    ForeignComment,
    /// A character outside the language; the parser reports it where it occurs.
    Unknown,
    /// End of input; produced by `tokenize`, never by the generated lexer.
    Eof,
}

/// Extends a `/*` token to its `*/`, or to the end of input when unterminated.
fn block_comment(lexer: &mut logos::Lexer<TokenKind>) {
    let rest = lexer.remainder();
    let length = rest.find("*/").map_or(rest.len(), |at| at + 2);
    lexer.bump(length);
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub(crate) struct Lexed {
    pub tokens: Vec<Token>,
    /// Zero-width token at the very end of the source.
    pub eof: Token,
    pub diagnostics: Vec<Diagnostic>,
}

/// Splits `source` into tokens in one linear pass; unrecognised characters become `Unknown` tokens.
/// Text before byte `base` is skipped; lines and columns are counted from there, but offsets from the start.
pub(crate) fn tokenize(source: &str, base: usize) -> Lexed {
    let mut tokens = Vec::new();
    let mut diagnostics = Vec::new();
    let mut position = Position {
        offset: base,
        ..Position::START
    };
    let mut advance_to = |offset: usize| {
        let text = source.get(position.offset..offset).unwrap_or_default();
        position = position.advance(text);
        position
    };
    for (result, range) in TokenKind::lexer(source.get(base..).unwrap_or_default()).spanned() {
        let start = advance_to(base + range.start);
        let end = advance_to(base + range.end);
        let span = Span { start, end };
        match result.unwrap_or(TokenKind::Unknown) {
            TokenKind::ForeignComment => {
                diagnostics.push(Diagnostic::syntax("comments are written `// ...`", span));
            }
            kind => tokens.push(Token { kind, span }),
        }
    }
    let end = advance_to(source.len());
    Lexed {
        tokens,
        eof: Token {
            kind: TokenKind::Eof,
            span: Span { start: end, end },
        },
        diagnostics,
    }
}

/// Hint for a `.` that touches a number, as in `.5` or `5.`.
pub(crate) const DECIMAL_POINT_HINT: &str =
    "a decimal point needs digits on both sides, e.g. `0.5`";

/// Suggests the `.arc` spelling for the start of an `Unknown` token, if there is an obvious one.
pub(crate) fn spelling_hint(text: &str) -> Option<&'static str> {
    Some(match text.chars().next()? {
        '⁰' | '¹' | '²' | '³' | '⁴'..='⁹' | '⁻' => "write powers as `^2` or `^-1`",
        '·' | '⋅' | '×' | '∙' => "use `*` to multiply",
        '÷' | '∕' => "use `/` to divide",
        '−' | '–' | '—' => "use the ASCII `-`",
        '→' => "use `->`",
        '↔' | '⇌' => "use `<->`",
        '≤' => "use `<=`",
        '≥' => "use `>=`",
        '≠' => "use `!=`",
        '&' | '∧' => "use `&&` to combine conditions",
        '|' | '∨' => "use `||` for alternatives",
        '¬' => "use `!` to negate a condition",
        _ => return None,
    })
}
