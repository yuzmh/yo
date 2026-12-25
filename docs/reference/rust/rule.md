# yo-rule and yo-mac

`yo-mac` has the procedural macro `rules!`. `yo-rule` re-exports it and describes its syntax in the
documentation. Together they turn rewrite rules into data.

- `rules!` declares catalogs of rules as a static slice of `Rule`. The syntax is in
  [Writing rules](../../rust/rules.md).
- `Rule`, `Expr`, `Guard`, `Kind`, `Lit`, `Rel`, `Src`, `Step` and `Var` describe a rule once it is data.
- `Matcher` compiles any choice of rules, and finds all of them at once. A search gives a `Found`, with a
  `Match` if a rule applies. A `Host` tells the matcher
  what the operations of the language are, and what it knows about the values.
- `Plan`, `Call`, `Sort` and `Type` describe how a result is built.

The rules of the repository are in the catalogs of `yo-opt`, see [yo-opt](opt.md).
