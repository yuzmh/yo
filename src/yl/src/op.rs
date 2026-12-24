//! Operations and their properties.

use std::{fmt, ops::BitOr};

use crate::{Scalar, fold::from_f64};

/// Properties of an operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Class(u16);

impl Class {
    /// Computes a value from its operands and nothing else.
    pub const PURE: Self = Self(1);
    /// Gives the same result with its first two operands exchanged.
    pub const COMM: Self = Self(2);
    /// Works on each element. Operands and result have the same lanes or shape.
    pub const ELEM: Self = Self(4);
    /// Compares, and gives Booleans.
    pub const CMP: Self = Self(8);
    /// Converts the element type.
    pub const CAST: Self = Self(16);
    /// Has integer operands.
    pub const INT: Self = Self(32);
    /// Has floating-point operands.
    pub const FLOAT: Self = Self(64);
    /// May be undefined, so that it must not run where the program would not.
    pub const TRAP: Self = Self(128);
    /// Reads memory.
    pub const READ: Self = Self(256);
    /// Writes memory, or orders it.
    pub const WRITE: Self = Self(512);
    /// Owns blocks or ends one.
    pub const FLOW: Self = Self(1024);
    /// Lies outside of blocks: constants, parameters and results.
    pub const FREE: Self = Self(2048);

    /// Returns whether all properties of `other` hold.
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Class {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Unites properties, given by their names.
macro_rules! class {
    ($($c:ident)*) => { Class(0 $(| Class::$c.0)*) };
}

/// Declares the operations and their table. A line gives the variant, the name in
/// the text (with an underscore if it is a keyword of Rust), the number of operands
/// and the properties.
macro_rules! ops {
    ($($(#[$doc:meta])* $name:ident $text:ident $arity:literal [$($c:ident)*];)*) => {
        /// An operation.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Op {
            $($(#[$doc])* $name,)*
        }

        impl Op {
            /// Every operation.
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            /// The name, the number of operands and the properties of each.
            const TABLE: &'static [(&'static str, u8, Class)] =
                &[$((stringify!($text), $arity, class!($($c)*)),)*];
        }
    };
}

ops! {
    /// A constant. Its bits stand in place of the operands. Tiles and vectors
    /// have it in every element.
    Const const_ 0 [PURE FREE];
    /// A parameter of the kernel.
    Param param 0 [PURE FREE];
    /// A parameter of a block.
    Arg arg 0 [PURE FREE];
    /// One result of a `Loop`, `Repeat` or `If`.
    Result result 0 [PURE FREE];

    /// Sum.
    Add add 2 [PURE COMM ELEM INT];
    /// Difference.
    Sub sub 2 [PURE ELEM INT];
    /// Product.
    Mul mul 2 [PURE COMM ELEM INT];
    /// Unsigned quotient.
    UDiv udiv 2 [PURE ELEM INT TRAP];
    /// Signed quotient, rounded toward zero.
    SDiv sdiv 2 [PURE ELEM INT TRAP];
    /// Unsigned remainder.
    URem urem 2 [PURE ELEM INT TRAP];
    /// Signed remainder with the sign of the dividend.
    SRem srem 2 [PURE ELEM INT TRAP];
    /// Upper half of the unsigned product.
    MulHiU mulhi_u 2 [PURE COMM ELEM INT];
    /// Upper half of the signed product.
    MulHiS mulhi_s 2 [PURE COMM ELEM INT];
    /// Bitwise and.
    And and 2 [PURE COMM ELEM INT];
    /// Bitwise or.
    Or or 2 [PURE COMM ELEM INT];
    /// Bitwise exclusive or.
    Xor xor 2 [PURE COMM ELEM INT];
    /// Shift to the left.
    Shl shl 2 [PURE ELEM INT];
    /// Shift to the right that fills with zeros.
    LShr lshr 2 [PURE ELEM INT];
    /// Shift to the right that fills with the sign.
    AShr ashr 2 [PURE ELEM INT];
    /// Unsigned minimum.
    UMin umin 2 [PURE COMM ELEM INT];
    /// Unsigned maximum.
    UMax umax 2 [PURE COMM ELEM INT];
    /// Signed minimum.
    SMin smin 2 [PURE COMM ELEM INT];
    /// Signed maximum.
    SMax smax 2 [PURE COMM ELEM INT];
    /// Unsigned sum that stops at the greatest value.
    UAddSat uadd_sat 2 [PURE COMM ELEM INT];
    /// Unsigned difference that stops at zero.
    USubSat usub_sat 2 [PURE ELEM INT];
    /// Signed sum that stops at the limits.
    SAddSat sadd_sat 2 [PURE COMM ELEM INT];
    /// Signed difference that stops at the limits.
    SSubSat ssub_sat 2 [PURE ELEM INT];
    /// Number of ones.
    Popcnt popcnt 1 [PURE ELEM INT];
    /// Number of leading zeros, which is the width for zero.
    Clz clz 1 [PURE ELEM INT];
    /// Number of trailing zeros, which is the width for zero.
    Ctz ctz 1 [PURE ELEM INT];
    /// Bits in the opposite order.
    BitRev bitrev 1 [PURE ELEM INT];
    /// Upper bits of `a:b` shifted to the left by `c` modulo the width.
    Fshl fshl 3 [PURE ELEM INT];
    /// Puts the lowest bits of the first operand, in their order, where the second has
    /// ones. All others are zero.
    Pdep pdep 2 [PURE ELEM INT];
    /// Moves the bits of the first operand where the second has ones to the lowest
    /// places, in their order. The upper bits are zero.
    Pext pext 2 [PURE ELEM INT];
    /// Lower half of the product without carries, where partial products are combined by
    /// exclusive or.
    ClMul clmul 2 [PURE COMM ELEM INT];
    /// Upper half of the product without carries.
    ClMulHi clmul_hi 2 [PURE COMM ELEM INT];
    /// `a, b, c`: the sum of `c` and the four products of the bytes of `a` and `b`, which
    /// have no sign. Elements have 32 bits, and the sum wraps.
    UDot4 udot4 3 [PURE COMM ELEM INT];
    /// Like `udot4`, where all bytes have a sign.
    SDot4 sdot4 3 [PURE COMM ELEM INT];
    /// Like `udot4`, where only the bytes of `b` have a sign.
    USDot4 usdot4 3 [PURE ELEM INT];
    /// Like `sdot4`, but with two products of halves of 16 bits, which have a sign.
    SDot2 sdot2 3 [PURE COMM ELEM INT];

    /// Equal.
    Eq eq 2 [PURE COMM ELEM INT CMP];
    /// Not equal.
    Ne ne 2 [PURE COMM ELEM INT CMP];
    /// Unsigned less than.
    Ult ult 2 [PURE ELEM INT CMP];
    /// Unsigned less than or equal.
    Ule ule 2 [PURE ELEM INT CMP];
    /// Signed less than.
    Slt slt 2 [PURE ELEM INT CMP];
    /// Signed less than or equal.
    Sle sle 2 [PURE ELEM INT CMP];

    /// Floating-point sum.
    FAdd fadd 2 [PURE COMM ELEM FLOAT];
    /// Floating-point difference.
    FSub fsub 2 [PURE ELEM FLOAT];
    /// Floating-point product.
    FMul fmul 2 [PURE COMM ELEM FLOAT];
    /// Floating-point quotient.
    FDiv fdiv 2 [PURE ELEM FLOAT];
    /// Minimum that ignores a NaN, and orders -0 before +0.
    FMin fmin 2 [PURE COMM ELEM FLOAT];
    /// Maximum that ignores a NaN, and orders -0 before +0.
    FMax fmax 2 [PURE COMM ELEM FLOAT];
    /// `a * b + c`, rounded once.
    Fma fma 3 [PURE COMM ELEM FLOAT];
    /// Changes the sign.
    FNeg fneg 1 [PURE ELEM FLOAT];
    /// Clears the sign.
    FAbs fabs 1 [PURE ELEM FLOAT];
    /// Magnitude of the first with the sign of the second.
    CopySign copysign 2 [PURE ELEM FLOAT];
    /// Square root.
    Sqrt sqrt 1 [PURE ELEM FLOAT];
    /// Rounds down.
    Floor floor 1 [PURE ELEM FLOAT];
    /// Rounds up.
    Ceil ceil 1 [PURE ELEM FLOAT];
    /// Rounds to nearest, ties to even.
    Round round 1 [PURE ELEM FLOAT];
    /// Rounds toward zero.
    FTrunc ftrunc 1 [PURE ELEM FLOAT];
    /// Natural exponential.
    Exp exp 1 [PURE ELEM FLOAT];
    /// Power of two.
    Exp2 exp2 1 [PURE ELEM FLOAT];
    /// Natural logarithm.
    Log log 1 [PURE ELEM FLOAT];
    /// Binary logarithm.
    Log2 log2 1 [PURE ELEM FLOAT];
    /// Sine.
    Sin sin 1 [PURE ELEM FLOAT];
    /// Cosine.
    Cos cos 1 [PURE ELEM FLOAT];
    /// Hyperbolic tangent.
    Tanh tanh 1 [PURE ELEM FLOAT];
    /// Power.
    Pow pow 2 [PURE ELEM FLOAT];

    /// Equal, and no NaN.
    FEq feq 2 [PURE COMM ELEM FLOAT CMP];
    /// Not equal, or a NaN.
    FNe fne 2 [PURE COMM ELEM FLOAT CMP];
    /// Less than, and no NaN.
    FLt flt 2 [PURE ELEM FLOAT CMP];
    /// Less than or equal, and no NaN.
    FLe fle 2 [PURE ELEM FLOAT CMP];

    /// The second operand where the first is true, else the third.
    Select select 3 [PURE ELEM];

    /// Widens with zeros.
    Zext zext 1 [PURE ELEM INT CAST];
    /// Widens with the sign.
    Sext sext 1 [PURE ELEM INT CAST];
    /// Keeps the lower bits.
    Trunc trunc 1 [PURE ELEM INT CAST];
    /// Converts a signed integer.
    SToF stof 1 [PURE ELEM INT CAST];
    /// Converts an unsigned integer.
    UToF utof 1 [PURE ELEM INT CAST];
    /// Converts to a signed integer, with saturation.
    FToS ftos 1 [PURE ELEM FLOAT CAST];
    /// Converts to an unsigned integer, with saturation.
    FToU ftou 1 [PURE ELEM FLOAT CAST];
    /// Converts between floating-point types.
    FCast fcast 1 [PURE ELEM FLOAT CAST];
    /// Reinterprets the bits.
    Bitcast bitcast 1 [PURE ELEM CAST];

    /// A scalar in every element.
    Splat splat 1 [PURE];
    /// The index of each lane, or of each element of a tile in row-major order.
    Iota iota 0 [PURE];
    /// One lane, whose number is the immediate.
    Extract extract 1 [PURE];
    /// A vector with one lane replaced, whose number is the immediate.
    Insert insert 2 [PURE];
    /// For each element of the second operand, the lane of the first with this number.
    /// The first is a vector and shared by all elements. Numbers have no sign. One that
    /// no lane has gives poison.
    Lookup lookup 2 [PURE];
    /// The lanes of a vector where a mask is true, in their order, then zeros:
    /// `vector, mask`.
    Compress compress 2 [PURE];
    /// The same elements in row-major order with another shape.
    Reshape reshape 1 [PURE];
    /// Repeats dimensions of extent 1, and adds outer ones.
    Broadcast broadcast 1 [PURE];
    /// Exchanges dimensions. Four bits of the immediate name the source of each.
    Permute permute 1 [PURE];
    /// Combines a vector, or the dimensions of a tile in the bit set of the
    /// immediate, with the operation in `sub`. The order is unspecified.
    Reduce reduce 1 [PURE];
    /// Combines each element of the last dimension with all before it.
    Scan scan 1 [PURE];

    /// The index of the grid point in dimension `sub`.
    GroupId group_id 0 [PURE];
    /// The extent of the grid in dimension `sub`.
    Grid grid 0 [PURE];
    /// The number of this thread within its group.
    LocalId local_id 0 [PURE];
    /// Combines a value over the subgroup.
    SubReduce sub_reduce 1 [];
    /// Combines a value over the subgroup threads up to this one.
    SubScan sub_scan 1 [];
    /// The number of this subgroup within its group.
    SubId sub_id 0 [PURE];
    /// Waits for the group, and makes its writes visible to it.
    Barrier barrier 0 [READ WRITE];

    /// Memory of the group or thread. The elements have the type in `sub`, and
    /// their number is the immediate. Its contents are undefined at first.
    Alloc alloc 0 [];
    /// Reads elements: `ptr, index`. A vector with a scalar index is contiguous.
    Load load 2 [READ TRAP];
    /// Reads elements where a mask is true: `ptr, index, mask`.
    LoadMask load_mask 3 [READ];
    /// Writes elements: `ptr, index, value`.
    Store store 3 [WRITE];
    /// Writes elements where a mask is true: `ptr, index, value, mask`.
    StoreMask store_mask 4 [WRITE];
    /// Replaces an element by its combination with a value through the operation in
    /// `sub`, and returns the old one: `ptr, index, value`. `Select` exchanges.
    Atomic atomic 3 [READ WRITE];
    /// Replaces an element that equals the third operand by the fourth, and
    /// returns the old one: `ptr, index, expected, new`.
    Cas cas 4 [READ WRITE];
    /// States that a condition holds. Undefined if it does not.
    Assume assume 1 [WRITE];

    /// Counts from the first operand up to the second, exclusive and signed, in
    /// steps of the third, which is positive. The others start the carried values.
    Loop loop_ 3 [FLOW];
    /// Runs its block, whose `yield` gives a condition to go on, then the carried
    /// values.
    Repeat repeat 0 [FLOW];
    /// Runs the first block if the condition is true, else the second.
    If if_ 1 [FLOW];
    /// Ends a block with the values it gives.
    Yield yield_ 0 [FLOW];
}

impl Op {
    /// Returns the operation with the given number.
    pub(crate) fn from_code(code: u8) -> Self {
        Self::ALL[code as usize]
    }

    /// Returns the name.
    pub(crate) fn name(self) -> &'static str {
        Self::TABLE[self as usize].0.trim_end_matches('_')
    }

    /// Returns the number of operands. Loops, `Repeat` and `Yield` take more.
    pub fn arity(self) -> usize {
        Self::TABLE[self as usize].1 as usize
    }

    /// Returns whether all given properties hold.
    pub fn has(self, class: Class) -> bool {
        Self::TABLE[self as usize].2.has(class)
    }

    /// Returns whether this adds the products of parts of words, which have 32 bits.
    pub fn is_dot(self) -> bool {
        matches!(self, Self::UDot4 | Self::SDot4 | Self::USDot4 | Self::SDot2)
    }

    /// Returns whether [`Op::Reduce`], [`Op::Scan`] and [`Op::Atomic`] accept the
    /// operation in `sub`.
    pub(crate) fn is_monoid(self) -> bool {
        use Op::*;

        matches!(
            self,
            Add | Mul | And | Or | Xor | UMin | UMax | SMin | SMax | FAdd | FMul | FMin | FMax
        )
    }

    /// Returns the bits of the value that a monoid keeps unchanged.
    pub fn identity(self, elem: Scalar) -> u64 {
        let ones = elem.mask();
        let sign = 1u64 << (elem.bits() - 1);
        let real = |v: f64| from_f64(elem, v);

        match self {
            Self::Mul => 1,
            Self::And | Self::UMin => ones,
            Self::SMin => ones >> 1,
            Self::SMax => sign,
            Self::FAdd => real(-0.0),
            Self::FMul => real(1.0),
            Self::FMin | Self::FMax => real(f64::NAN),
            _ => 0,
        }
    }
}

impl fmt::Debug for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What an instruction may assume or relax. The meaning of a bit depends on the
/// operation: integer, floating point, memory or loop.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Flags(pub u8);

impl Flags {
    /// No flag.
    pub const NONE: Self = Self(0);

    /// The signed result does not wrap.
    pub const NSW: Self = Self(1);
    /// The unsigned result does not wrap.
    pub const NUW: Self = Self(2);
    /// Division or shift leaves no remainder.
    pub const EXACT: Self = Self(4);
    /// The operands of `or` share no bit.
    pub const DISJOINT: Self = Self(8);

    /// No operand or result is NaN.
    pub const NNAN: Self = Self(1);
    /// No operand or result is infinite.
    pub const NINF: Self = Self(2);
    /// The sign of zero is insignificant.
    pub const NSZ: Self = Self(4);
    /// Division may multiply with the reciprocal.
    pub const ARCP: Self = Self(8);
    /// A product and a sum may round once.
    pub const CONTRACT: Self = Self(16);
    /// Operations may be regrouped.
    pub const REASSOC: Self = Self(32);
    /// Functions may be approximated.
    pub const AFN: Self = Self(64);
    /// All of the above.
    pub const FAST: Self = Self(127);

    /// The memory does not change while the kernel runs.
    pub const INVARIANT: Self = Self(1);

    /// The iterations of a loop are independent.
    pub const PARALLEL: Self = Self(1);

    /// Returns whether all flags of `other` are set.
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Flags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}
