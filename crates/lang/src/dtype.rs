//! Element types with a sign, and numbers of the host.
//!
//! Yolang has integers without a sign. Here the sign is part of the type, and chooses
//! the operations.

use std::fmt;

use yo_yl::{Op, Scalar, eval};

/// The type of an element with its sign.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DType {
    /// The type that kernels see.
    pub elem: Scalar,

    /// Whether numbers may be negative.
    pub signed: bool,
}

impl DType {
    /// A Boolean, which takes one bit.
    pub const U1: Self = Self::unsigned(Scalar::BOOL);
    /// An unsigned integer of 2 bits.
    pub const U2: Self = Self::unsigned(Scalar::int(2));
    /// An unsigned integer of 4 bits.
    pub const U4: Self = Self::unsigned(Scalar::int(4));
    /// An unsigned integer of 8 bits.
    pub const U8: Self = Self::unsigned(Scalar::I8);
    /// An unsigned integer of 16 bits.
    pub const U16: Self = Self::unsigned(Scalar::I16);
    /// An unsigned integer of 32 bits.
    pub const U32: Self = Self::unsigned(Scalar::I32);
    /// An unsigned integer of 64 bits.
    pub const U64: Self = Self::unsigned(Scalar::I64);
    /// A signed integer of 8 bits.
    pub const I8: Self = Self::signed(Scalar::I8);
    /// A signed integer of 16 bits.
    pub const I16: Self = Self::signed(Scalar::I16);
    /// A signed integer of 32 bits.
    pub const I32: Self = Self::signed(Scalar::I32);
    /// A signed integer of 64 bits.
    pub const I64: Self = Self::signed(Scalar::I64);
    /// Half precision.
    pub const F16: Self = Self::signed(Scalar::F16);
    /// The upper half of single precision.
    pub const BF16: Self = Self::signed(Scalar::BF16);
    /// Single precision.
    pub const F32: Self = Self::signed(Scalar::F32);
    /// Double precision.
    pub const F64: Self = Self::signed(Scalar::F64);

    /// Every type with its name.
    pub const ALL: [(&'static str, Self); 15] = [
        ("u1", Self::U1),
        ("u2", Self::U2),
        ("u4", Self::U4),
        ("u8", Self::U8),
        ("u16", Self::U16),
        ("u32", Self::U32),
        ("u64", Self::U64),
        ("i8", Self::I8),
        ("i16", Self::I16),
        ("i32", Self::I32),
        ("i64", Self::I64),
        ("f16", Self::F16),
        ("bf16", Self::BF16),
        ("f32", Self::F32),
        ("f64", Self::F64),
    ];

    /// Integers without a sign.
    pub const UINT: &[Self] = Self::NUM.split_at(6).0;
    /// Integers with a sign.
    pub const SINT: &[Self] = Self::INT.split_at(6).1;
    /// All integers.
    pub const INT: &[Self] = Self::NUM.split_at(10).0;
    /// All types with a fraction.
    pub const FLOAT: &[Self] = Self::NUM.split_at(10).1;

    /// All types but the Boolean.
    pub const NUM: &[Self] = &[
        Self::U2,
        Self::U4,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::BF16,
        Self::F32,
        Self::F64,
    ];

    /// The groups of types with their names.
    pub const GROUPS: [(&'static str, &'static [Self]); 5] = [
        ("UInt", Self::UINT),
        ("SInt", Self::SINT),
        ("Int", Self::INT),
        ("Float", Self::FLOAT),
        ("Num", Self::NUM),
    ];

    const fn unsigned(elem: Scalar) -> Self {
        Self {
            elem,
            signed: false,
        }
    }

    const fn signed(elem: Scalar) -> Self {
        Self { elem, signed: true }
    }

    /// Returns the name, such as `f32`.
    pub fn name(self) -> &'static str {
        let known = Self::ALL.iter().find(|(_, t)| *t == self);

        known.map_or("unknown", |(name, _)| name)
    }

    /// Returns the type with a name.
    pub fn named(name: &str) -> Option<Self> {
        let known = Self::ALL.iter().find(|(n, _)| *n == name);

        known.map(|&(_, dtype)| dtype)
    }

    /// Returns whether this is a floating-point type.
    pub fn is_float(self) -> bool {
        self.elem.is_float()
    }

    /// Returns the width in bits.
    pub fn bits(self) -> u32 {
        self.elem.bits()
    }

    /// Returns the least and the greatest integer.
    pub fn limits(self) -> (i128, i128) {
        let bits = self.bits();

        if self.signed {
            (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        } else {
            (0, (1 << bits) - 1)
        }
    }

    /// Returns the least and the greatest number, which are finite.
    pub fn range(self) -> (Num, Num) {
        let most = match self.elem {
            Scalar::F16 => 65504.0,
            Scalar::BF16 => self.decode(0x7F7F).real(),
            Scalar::F32 => f64::from(f32::MAX),
            Scalar::F64 => f64::MAX,

            _ => {
                let (least, greatest) = self.limits();
                return (Num::Int(least), Num::Int(greatest));
            }
        };

        (Num::Real(-most), Num::Real(most))
    }

    /// Returns whether this type has all values of another, so that a conversion
    /// loses nothing.
    pub fn holds(self, other: Self) -> bool {
        let digits = |t: Scalar| match t {
            Scalar::F16 => 11,
            Scalar::BF16 => 8,
            Scalar::F32 => 24,
            _ => 53,
        };
        let bits = other.bits();

        match (self.is_float(), other.is_float()) {
            (true, true) => {
                self == other || self.bits() > bits && digits(self.elem) > digits(other.elem)
            }
            (true, false) => bits - u32::from(other.signed) <= digits(self.elem),
            (false, true) => false,

            (false, false) => {
                let (min, max) = self.limits();
                let (low, high) = other.limits();

                min <= low && high <= max
            }
        }
    }

    /// Returns the type of a result from two tensors.
    ///
    /// It is the smallest type that has all values of both. There are two exceptions,
    /// so that types do not grow without need: an integer never widens a float, and
    /// u64 with a signed integer gives i64.
    pub fn promote(self, other: Self) -> Self {
        match (self.is_float(), other.is_float()) {
            (true, false) => return self,
            (false, true) => return other,
            _ => {}
        }

        let both = |t: &Self| t.holds(self) && t.holds(other);
        let known = Self::ALL.iter().map(|(_, t)| *t);
        let least = known.filter(|t| t.is_float() == self.is_float()).find(both);

        least.unwrap_or(Self::I64)
    }

    /// Returns the type that a number of the host has next to a tensor of this type:
    /// this one, unless the number is of a richer kind.
    pub fn with(self, num: Num) -> Self {
        match num {
            Num::Real(_) if !self.is_float() => Self::F32,
            Num::Int(_) if self == Self::U1 => Self::I32,
            _ => self,
        }
    }

    /// Returns the bits of a number, or why the type has no such number. A float
    /// takes the nearest value.
    #[inline]
    pub fn encode(self, num: Num) -> Result<u64, String> {
        if self.is_float() {
            // An integer that went through double precision would be rounded twice.
            let (op, from, bits) = match num {
                Num::Int(v) if i64::try_from(v).is_ok() => (Op::SToF, Scalar::I64, v as u64),
                Num::Int(v) if u64::try_from(v).is_ok() => (Op::UToF, Scalar::I64, v as u64),
                _ => (Op::FCast, Scalar::F64, num.real().to_bits()),
            };
            let bits = eval(op, from, self.elem, &[bits]);

            return Ok(bits.expect("every number has a nearest float"));
        }

        let int = match num {
            Num::Bool(v) => i128::from(v),
            Num::Int(v) => v,
            Num::Real(v) => return Err(format!("{v:?} is no integer")),
        };
        let (min, max) = self.limits();

        if int < min || int > max {
            return Err(format!(
                "{int} does not fit into {}, which has {min} to {max}",
                self.name()
            ));
        }

        Ok(int as u64 & self.elem.mask())
    }

    /// Returns the number with the given bits.
    pub fn decode(self, bits: u64) -> Num {
        if self.is_float() {
            let wide = eval(Op::FCast, self.elem, Scalar::F64, &[bits]);

            return Num::Real(f64::from_bits(wide.unwrap_or(bits)));
        }
        if self == Self::U1 {
            return Num::Bool(bits & 1 == 1);
        }
        if !self.signed {
            return Num::Int(i128::from(bits));
        }

        Num::Int(i128::from(self.elem.signed(bits)))
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A number of the host, which takes the type that its surroundings need.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Num {
    /// A Boolean.
    Bool(bool),
    /// An integer.
    Int(i128),
    /// A float.
    Real(f64),
}

impl Num {
    /// Returns the type that the number has if nothing else decides.
    pub fn dtype(self) -> DType {
        match self {
            Self::Bool(_) => DType::U1,
            Self::Int(_) => DType::I32,
            Self::Real(_) => DType::F32,
        }
    }

    /// Returns the number as a float.
    pub fn real(self) -> f64 {
        match self {
            Self::Bool(v) => f64::from(u8::from(v)),
            Self::Int(v) => v as f64,
            Self::Real(v) => v,
        }
    }

    /// Returns whether both are the same constant. Unlike with `==`, a NaN is itself, and
    /// the zeros of both signs differ.
    pub fn same(self, other: Self) -> bool {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => a.to_bits() == b.to_bits(),
            _ => self == other,
        }
    }
}

/// Writes a number as Python does, but floats with the digits of single precision if
/// `self` came from one.
impl fmt::Display for Num {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(v) => f.write_str(if *v { "True" } else { "False" }),
            Self::Int(v) => write!(f, "{v}"),
            Self::Real(v) if v.is_nan() => f.write_str("nan"),
            Self::Real(v) => {
                let single = *v as f32;

                if f64::from(single) == *v {
                    write!(f, "{single:?}")
                } else {
                    write!(f, "{v:?}")
                }
            }
        }
    }
}

/// A number of Rust that an element can be.
pub trait Element: Copy {
    /// The type of the element.
    const DTYPE: DType;

    /// Returns the bits, widened with zeros.
    fn bits(self) -> u64;

    /// Returns the number with the given bits.
    fn of(bits: u64) -> Self;
}

/// Implements [`Element`], [`From`] for [`Num`], from the number and its variant.
macro_rules! element {
    ($($t:ident $dtype:ident $num:ident $to:expr, $of:expr;)*) => { $(
        impl Element for $t {
            const DTYPE: DType = DType::$dtype;

            fn bits(self) -> u64 {
                $to(self)
            }

            fn of(bits: u64) -> Self {
                $of(bits)
            }
        }

        impl From<$t> for Num {
            fn from(v: $t) -> Self {
                Self::$num(v.into())
            }
        }
    )* };
}

element! {
    bool U1 Bool u64::from, |v| v & 1 == 1;
    u8 U8 Int u64::from, |v| v as u8;
    u16 U16 Int u64::from, |v| v as u16;
    u32 U32 Int u64::from, |v| v as u32;
    u64 U64 Int |v| v, |v| v;
    i8 I8 Int |v| u64::from(v as u8), |v| v as i8;
    i16 I16 Int |v| u64::from(v as u16), |v| v as i16;
    i32 I32 Int |v| u64::from(v as u32), |v| v as i32;
    i64 I64 Int |v| v as u64, |v| v as i64;
    f32 F32 Real |v: f32| u64::from(v.to_bits()), |v| f32::from_bits(v as u32);
    f64 F64 Real |v: f64| v.to_bits(), f64::from_bits;
}
