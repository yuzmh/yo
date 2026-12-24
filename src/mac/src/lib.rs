//! The syntax of rewrite rules. `yo-rule` exports and describes [`rules!`].

mod emit;
mod parse;
mod word;

use proc_macro::TokenStream;

/// Declares a catalog of rules as plain data. The documentation of `yo-rule`
/// describes the syntax.
#[proc_macro]
pub fn rules(input: TokenStream) -> TokenStream {
    match parse::catalog(input) {
        Ok(catalog) => emit::catalog(&catalog),
        Err(error) => emit::error(&error),
    }
}
