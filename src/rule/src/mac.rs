//! The syntax of catalogs.

/// Declares a catalog of rules. See the [crate documentation](crate).
///
/// The path after `use` leads to a module with the modules `op` and `flag`, whose
/// constants give the operations and flags their lowercase names.
#[macro_export]
macro_rules! rules {
    (
        use $($lang:ident)::+;
        $(#[$meta:meta])*
        $vis:vis static $catalog:ident;
        $($name:ident {
            $op:ident $(.$flag:ident)* ($($args:tt)*) $(if [$($guard:tt)*])? => $($to:tt)*
        })*
    ) => {
        $(#[$meta])*
        $vis static $catalog: &[$crate::Rule<$($lang)::+::Op>] = {
            #[allow(unused_imports)]
            use $($lang)::+::{flag, op};

            &[$($crate::Rule {
                name: stringify!($name),
                from: $crate::Pat::Node {
                    op: op::$op,
                    flags: 0 $(| flag::$flag)*,
                    ty: None,
                    args: $crate::pattern!([] $($args)*),
                },
                guards: $crate::guard!([] $($($guard)*)?),
                to: $crate::pattern!([] $($to)*)[0],
            },)*]
        };
    };
}

/// Parses patterns with commas between them into a slice.
#[doc(hidden)]
#[macro_export]
macro_rules! pattern {
    ([$($done:expr,)*]) => { &[$($done,)*] };

    ([$($done:expr,)*] bits($v:ident) $(, $($rest:tt)*)?) => {
        $crate::pattern!([$($done,)* $crate::Pat::Bits(stringify!($v)),] $($($rest)*)?)
    };

    ([$($done:expr,)*]
        $op:ident $(.$flag:ident)* $(@ $ty:ident)? ($($args:tt)*) $(, $($rest:tt)*)?
    ) => {
        $crate::pattern!([$($done,)* $crate::Pat::Node {
            op: op::$op,
            flags: 0 $(| flag::$flag)*,
            ty: $crate::option!($($ty)?),
            args: $crate::pattern!([] $($args)*),
        },] $($($rest)*)?)
    };

    ([$($done:expr,)*] # $c:ident $(, $($rest:tt)*)?) => {
        $crate::pattern!([$($done,)* $crate::Pat::Const(stringify!($c)),] $($($rest)*)?)
    };

    ([$($done:expr,)*] $v:ident $(, $($rest:tt)*)?) => {
        $crate::pattern!([$($done,)* $crate::Pat::Var(stringify!($v)),] $($($rest)*)?)
    };

    ([$($done:expr,)*] - $lit:literal $(, $($rest:tt)*)?) => {
        $crate::pattern!([$($done,)* $crate::Pat::Lit($crate::lit!(- $lit)),] $($($rest)*)?)
    };

    ([$($done:expr,)*] $lit:literal $(, $($rest:tt)*)?) => {
        $crate::pattern!([$($done,)* $crate::Pat::Lit($crate::lit!($lit)),] $($($rest)*)?)
    };
}

/// Parses guards with commas between them into a slice.
#[doc(hidden)]
#[macro_export]
macro_rules! guard {
    ([$($done:expr,)*]) => { &[$($done,)*] };

    ([$($done:expr,)*] bits($a:ident) < bits($b:ident) $(, $($rest:tt)*)?) => {
        $crate::guard!([$($done,)*
            $crate::Guard::Width(stringify!($a), $crate::Rel::Lt, stringify!($b)),
        ] $($($rest)*)?)
    };

    ([$($done:expr,)*] bits($a:ident) <= bits($b:ident) $(, $($rest:tt)*)?) => {
        $crate::guard!([$($done,)*
            $crate::Guard::Width(stringify!($a), $crate::Rel::Le, stringify!($b)),
        ] $($($rest)*)?)
    };

    ([$($done:expr,)*] bits($a:ident) == bits($b:ident) $(, $($rest:tt)*)?) => {
        $crate::guard!([$($done,)*
            $crate::Guard::Width(stringify!($a), $crate::Rel::Eq, stringify!($b)),
        ] $($($rest)*)?)
    };

    ([$($done:expr,)*] bits($a:ident) == $n:literal $(, $($rest:tt)*)?) => {
        $crate::guard!([$($done,)*
            $crate::Guard::Fixed(stringify!($a), $crate::Rel::Eq, $n),
        ] $($($rest)*)?)
    };

    ([$($done:expr,)*] $op:ident ($($args:tt)*) $(, $($rest:tt)*)?) => {
        $crate::guard!([$($done,)*
            $crate::Guard::Holds($crate::pattern!([] $op($($args)*))[0]),
        ] $($($rest)*)?)
    };
}

/// Turns an optional name into an option.
#[doc(hidden)]
#[macro_export]
macro_rules! option {
    () => {
        None
    };

    ($v:ident) => {
        Some(stringify!($v))
    };
}

/// Tells integers from floating-point numbers by their type.
#[doc(hidden)]
#[macro_export]
macro_rules! lit {
    ($($v:tt)*) => {{
        const LIT: $crate::Lit = $crate::Number($($v)*).lit();
        LIT
    }};
}
