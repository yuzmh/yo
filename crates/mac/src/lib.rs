//! The syntax of rewrite rules. `yo-rule` exports and describes [`rules!`].

mod emit;
mod parse;
mod tree;
mod word;

use proc_macro::TokenStream;

/// Declares catalogs of rules as plain data. The documentation of `yo-rule`
/// describes the syntax.
#[proc_macro]
pub fn rules(input: TokenStream) -> TokenStream {
    match parse::catalogs(input) {
        Ok((lang, catalogs)) => catalogs.iter().map(|c| emit::catalog(&lang, c)).collect(),
        Err(error) => emit::error(&error),
    }
}
