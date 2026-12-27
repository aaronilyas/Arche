//! Token cursor shared by the parser modules: lookahead, error reporting and recovery.
//! Input: `&str` source; outputs: `Token`s, `Parsed<T>` results and accumulated `Diagnostic`s.

use crate::ast::Ident;
use crate::diagnostic::Diagnostic;
use crate::lexer::{spelling_hint, tokenize, Token, TokenKind, DECIMAL_POINT_HINT};
use crate::span::Span;

/// Deepest allowed nesting of parentheses, unary minus, calls and unit groups.
pub(crate) const MAX_NESTING: usize = 64;

/// Longest token text quoted in a message, in characters.
const MAX_QUOTED: usize = 40;

/// Marker for a failure whose diagnostic has already been recorded.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reported;

pub(crate) type Parsed<T> = Result<T, Reported>;

/// Parser state. Items live in `parser`, clauses in `parse_clause` and `parse_diagram`,
/// expressions in `parse_expr`, units in `parse_unit`.
pub(crate) struct Parser<'s> {
    source: &'s str,
    tokens: Vec<Token>,
    eof: Token,
    pos: usize,
    depth: usize,
    /// Nodes built so far in the current top-level expression.
    pub nodes: usize,
    /// How many expressions are being parsed, each inside a block of the previous one.
    pub expressions: usize,
    pub diagnostics: Vec<Diagnostic>,
    last_error: Option<usize>,
}

impl<'s> Parser<'s> {
    /// Parses `source` from byte `base` on.
    pub fn new(source: &'s str, base: usize) -> Self {
        let lexed = tokenize(source, base);
        Self {
            source,
            tokens: lexed.tokens,
            eof: lexed.eof,
            pos: 0,
            depth: 0,
            nodes: 0,
            expressions: 0,
            diagnostics: lexed.diagnostics,
            last_error: None,
        }
    }

    /// Returns the token `ahead` places after the current one; end-of-input repeats forever.
    pub fn peek_at(&self, ahead: usize) -> Token {
        let token = self.tokens.get(self.pos.saturating_add(ahead));
        token.copied().unwrap_or(self.eof)
    }

    pub fn peek(&self) -> Token {
        self.peek_at(0)
    }

    pub fn at(&self, kind: TokenKind) -> bool {
        self.peek().kind == kind
    }

    pub fn next_is(&self, kind: TokenKind) -> bool {
        self.peek_at(1).kind == kind
    }

    /// Number of tokens consumed so far.
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// The most recently consumed token.
    pub fn previous(&self) -> Option<Token> {
        self.previous_at(1)
    }

    /// The token consumed `behind` places before the current one.
    pub fn previous_at(&self, behind: usize) -> Option<Token> {
        self.tokens.get(self.pos.checked_sub(behind)?).copied()
    }

    /// Returns the span from `start` to the end of the last consumed token.
    pub fn span_from(&self, start: Span) -> Span {
        self.previous().map_or(start, |token| start.to(token.span))
    }

    pub fn text(&self, token: Token) -> &'s str {
        token.span.slice(self.source)
    }

    pub fn slice(&self, span: Span) -> &'s str {
        span.slice(self.source)
    }

    pub fn bump(&mut self) -> Token {
        let token = self.peek();
        self.pos = (self.pos + 1).min(self.tokens.len());
        token
    }

    /// Consumes a `>`, taking it off a `>=` as in `v: vec3<m>= x`.
    pub fn expect_closing_angle(&mut self) -> Parsed<()> {
        if let Some(token) = self.tokens.get_mut(self.pos) {
            if token.kind == TokenKind::Ge {
                token.kind = TokenKind::Assign;
                token.span.start = token.span.start.advance(">");
                return Ok(());
            }
        }
        self.expect(TokenKind::Gt, "`>` after the unit").map(|_| ())
    }

    pub fn eat(&mut self, kind: TokenKind) -> bool {
        let found = self.at(kind);
        if found {
            self.bump();
        }
        found
    }

    /// Consumes a token of `kind`, or reports that `expected` is missing.
    pub fn expect(&mut self, kind: TokenKind, expected: &str) -> Parsed<Token> {
        if self.at(kind) {
            Ok(self.bump())
        } else {
            self.unexpected(expected)
        }
    }

    pub fn ident(&mut self, expected: &str) -> Parsed<Ident> {
        let token = self.expect(TokenKind::Ident, expected)?;
        Ok(self.to_ident(token))
    }

    pub fn to_ident(&self, token: Token) -> Ident {
        Ident {
            name: self.text(token).to_owned(),
            span: token.span,
        }
    }

    /// Records a diagnostic, unless one already points at the same place (follow-on error).
    pub fn report(&mut self, diagnostic: Diagnostic) {
        let offset = diagnostic.span.start.offset;
        if self.last_error != Some(offset) {
            self.last_error = Some(offset);
            self.diagnostics.push(diagnostic);
        }
    }

    pub fn fail<T>(&mut self, message: impl Into<String>, span: Span) -> Parsed<T> {
        self.report(Diagnostic::syntax(message, span));
        Err(Reported)
    }

    /// Fails with "expected X, found Y" at the current token, plus a spelling hint if there is one.
    pub fn unexpected<T>(&mut self, expected: &str) -> Parsed<T> {
        let token = self.peek();
        let doubled_star = token.kind == TokenKind::Star
            && self.previous().is_some_and(|t| t.kind == TokenKind::Star);
        let hint = match token.kind {
            TokenKind::Unknown => spelling_hint(self.text(token)),
            TokenKind::Dot if self.touches_number() => Some(DECIMAL_POINT_HINT),
            _ if doubled_star => Some("use `^` for powers"),
            _ => None,
        };
        let found = self.describe(token);
        let hint = hint.map(|h| format!("; {h}")).unwrap_or_default();
        self.fail(
            format!("expected {expected}, found {found}{hint}"),
            token.span,
        )
    }

    /// Whether a number directly precedes or follows the current token, without whitespace.
    fn touches_number(&self) -> bool {
        let (span, next) = (self.peek().span, self.peek_at(1));
        let after = |t: Token| t.kind == TokenKind::Number && t.span.end == span.start;
        self.previous().is_some_and(after)
            || (next.kind == TokenKind::Number && next.span.start == span.end)
    }

    /// Names a token for use in a message, shortening very long text.
    pub fn describe(&self, token: Token) -> String {
        let text = self.text(token);
        let quoted = match text.char_indices().nth(MAX_QUOTED) {
            Some((end, _)) => format!("`{}...`", text.get(..end).unwrap_or_default()),
            None => format!("`{text}`"),
        };
        match token.kind {
            TokenKind::Eof => "end of input".to_owned(),
            TokenKind::Trait | TokenKind::Field | TokenKind::System | TokenKind::Diagram => {
                format!("reserved word {quoted}")
            }
            _ => quoted,
        }
    }

    /// Runs `parse` one nesting level deeper, failing at the current token past [`MAX_NESTING`].
    pub fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> Parsed<T>) -> Parsed<T> {
        if self.depth >= MAX_NESTING {
            let message = format!("nesting is deeper than {MAX_NESTING} levels");
            return self.fail(message, self.peek().span);
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    pub fn at_item_keyword(&self) -> bool {
        use TokenKind::{Diagram, Field, System, Trait};
        matches!(self.peek().kind, Trait | Field | System | Diagram)
    }

    /// Whether an item starts here. `field: V/m` does not count: that is a reserved word misused as a name.
    pub fn at_item_start(&self) -> bool {
        use TokenKind::{ColonColon, Eof, Ident, LBrace, LParen, Semi};
        let (next, third) = (self.peek_at(1).kind, self.peek_at(2).kind);
        // `import`, `fn`, `molecule`, and `network` are contextual keywords.
        (self.at_item_keyword() && matches!(next, Ident | LBrace | Eof))
            || (next == Ident && third == LParen && self.at_word("fn"))
            || (next == Ident && matches!(third, ColonColon | Semi) && self.at_word("import"))
            || (next == Ident
                && matches!(third, LBrace | Eof)
                && (self.at_word("molecule") || self.at_word("network")))
    }

    /// Whether the current item cannot continue: `}`, a new item, or end of input.
    pub fn at_body_end(&self) -> bool {
        self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) || self.at_item_start()
    }

    /// Whether the current token is the contextual keyword `word`.
    pub fn at_word(&self, word: &str) -> bool {
        self.at(TokenKind::Ident) && self.text(self.peek()) == word
    }

    /// Whether the current token is `name:`, which never occurs inside an expression or unit.
    pub fn at_label(&self) -> bool {
        self.at(TokenKind::Ident) && self.next_is(TokenKind::Colon)
    }

    /// Whether the current token is the clause label `name:` for one of `names`.
    pub fn at_keyword_label(&self, names: &[&str]) -> bool {
        self.at_label() && names.contains(&self.text(self.peek()))
    }

    /// Whether the current token is the first one on its line.
    pub fn at_line_start(&self) -> bool {
        self.previous()
            .is_none_or(|t| t.span.end.line < self.peek().span.start.line)
    }

    /// Skips until `stop` holds or input ends.
    pub fn skip_until(&mut self, stop: impl Fn(&Self) -> bool) {
        while !self.at(TokenKind::Eof) && !stop(self) {
            self.bump();
        }
    }
}
