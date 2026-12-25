//! The words of the syntax, and the operations that they mean.

/// Whether an operator without a modifier works on integers without sign, with sign,
/// or on floating-point numbers.
pub type Mode = char;

/// Words that choose the mode of an operator.
///
/// Sums, differences and products are the same with and without sign. In a result, `u`
/// and `s` give them the flags `nuw` and `nsw` if every such operation of the pattern
/// has them, and `us` gives both.
pub const MODES: [&str; 7] = ["u", "s", "us", "uw", "sw", "w", "f"];

/// The operators that may promise not to wrap.
pub const WRAP: [&str; 4] = ["+", "-", "*", "<<"];

/// Words that ask an operator for a flag, or give it one.
pub const FLAGS: [&str; 11] = [
    "nsw", "nuw", "exact", "disjoint", "nnan", "ninf", "nsz", "arcp", "contract", "reassoc", "afn",
];

/// The word that gives an operation of a result all flags of the matched one.
pub const SAME: &str = "same";

/// Types that a conversion can name.
pub const TYPES: [&str; 8] = ["i8", "i16", "i32", "i64", "f16", "bf16", "f32", "f64"];

/// Infix operators with their precedence, which is that of Rust, and their names for
/// each mode. Longer ones come first.
pub const INFIX: [(&str, u8, [&str; 3]); 19] = [
    ("||", 2, ["or"; 3]),
    ("&&", 3, ["and"; 3]),
    ("<<", 8, ["shl"; 3]),
    (">>", 8, ["lshr", "ashr", "lshr"]),
    ("<=", 4, ["ule", "sle", "fle"]),
    (">=", 4, ["ule", "sle", "fle"]),
    ("==", 4, ["eq", "eq", "feq"]),
    ("!=", 4, ["ne", "ne", "fne"]),
    ("<", 4, ["ult", "slt", "flt"]),
    (">", 4, ["ult", "slt", "flt"]),
    ("*", 10, ["mul", "mul", "fmul"]),
    ("/", 10, ["udiv", "sdiv", "fdiv"]),
    ("%", 10, ["urem", "srem", "urem"]),
    ("+", 9, ["add", "add", "fadd"]),
    ("-", 9, ["sub", "sub", "fsub"]),
    ("&", 7, ["and"; 3]),
    ("^", 6, ["xor"; 3]),
    ("|", 5, ["or"; 3]),
    ("?", 1, ["select"; 3]),
];

/// Functions whose name depends on the mode.
pub const NAMED: [(&str, [&str; 3]); 6] = [
    ("min", ["umin", "smin", "fmin"]),
    ("max", ["umax", "smax", "fmax"]),
    ("ext", ["zext", "sext", "fcast"]),
    ("mulhi", ["mulhi_u", "mulhi_s", "mulhi_u"]),
    ("add_sat", ["uadd_sat", "sadd_sat", "uadd_sat"]),
    ("sub_sat", ["usub_sat", "ssub_sat", "usub_sat"]),
];

/// Operations of a floating-point catalog that `under` gives no flags.
pub const PLAIN: [&str; 15] = [
    "feq", "fne", "flt", "fle", "and", "or", "xor", "eq", "ne", "stof", "utof", "ftos", "ftou",
    "bitcast", "fcast",
];

/// Functions that may be approximated.
pub const FUNCTIONS: [&str; 9] = [
    "exp", "exp2", "log", "log2", "sin", "cos", "tanh", "pow", "sqrt",
];

/// Returns the name for a mode.
pub fn pick(names: [&'static str; 3], mode: Mode) -> &'static str {
    match mode {
        'u' => names[0],
        's' => names[1],
        _ => names[2],
    }
}
