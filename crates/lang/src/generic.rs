//! Type parameters of kernels: names that stand for a type or a whole number.
//!
//! A launch gives them by name or through its arguments, and the kernel is compiled for
//! these [picks](Pick). Annotations refer to them by their position.

use std::fmt;

use crate::{DType, Elem, Lanes};

/// What a type parameter stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pick {
    /// A type.
    Type(DType),
    /// A whole number.
    Int(i64),
}

impl Pick {
    /// Returns whether this is a number.
    pub fn is_int(self) -> bool {
        matches!(self, Self::Int(_))
    }
}

impl From<DType> for Pick {
    fn from(dtype: DType) -> Self {
        Self::Type(dtype)
    }
}

impl From<i64> for Pick {
    fn from(n: i64) -> Self {
        Self::Int(n)
    }
}

impl fmt::Display for Pick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type(dtype) => write!(f, "{dtype}"),
            Self::Int(n) => write!(f, "{n}"),
        }
    }
}

/// One type parameter.
#[derive(Clone, Debug)]
pub struct Generic {
    /// The name, such as `T`.
    pub name: String,
    /// It stands for a number.
    pub is_int: bool,
    /// What it may stand for, or nothing for all.
    pub known: Vec<Pick>,
    /// What it stands for if a launch does not tell.
    pub default: Option<Pick>,
}

impl Generic {
    /// Returns a parameter that stands for one of some types, or for any without them.
    pub fn of(name: &str, known: &[DType]) -> Self {
        Self {
            name: name.into(),
            is_int: false,
            known: known.iter().map(|&d| Pick::Type(d)).collect(),
            default: None,
        }
    }

    /// Returns a parameter that stands for a whole number.
    pub fn int(name: &str) -> Self {
        Self {
            name: name.into(),
            is_int: true,
            known: Vec::new(),
            default: None,
        }
    }

    /// Returns why an argument by name is no pick.
    pub fn refuse(&self, v: impl fmt::Display) -> String {
        let kind = if self.is_int {
            "whole number"
        } else {
            "type such as yl.f32"
        };

        format!("`{}` is a {kind}, not {v}", self.name)
    }

    /// Returns the pick, if there is one and it is permitted.
    fn check(&self, pick: Option<Pick>) -> Result<Pick, String> {
        let name = &self.name;
        let pick = pick.or(self.default).ok_or_else(|| {
            if self.is_int {
                format!("no argument tells the number `{name}`: give it by name, as in {name}=4")
            } else {
                format!("no argument tells the type `{name}`: give it by name, as in {name}=yl.f32")
            }
        })?;

        if !self.known.is_empty() && !self.known.contains(&pick) {
            let names: Vec<_> = self.known.iter().map(Pick::to_string).collect();

            return Err(format!("`{name}` takes {}, not {pick}", names.join(" or ")));
        }

        Ok(pick)
    }
}

/// The type parameters of a kernel in order.
///
/// The host has to [`check`](Self::check) the elements of each parameter first. While
/// arguments are read, a list has the picks that are known so far. Errors are texts, to which
/// the caller adds the name of the kernel.
#[derive(Clone, Default, Debug)]
pub struct Generics(pub Vec<Generic>);

impl Generics {
    /// Returns whether there are none.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns a list without any pick.
    pub fn unknown(&self) -> Vec<Option<Pick>> {
        vec![None; self.0.len()]
    }

    /// Returns the position of the type parameter with a name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.0.iter().position(|g| g.name == name)
    }

    /// Fails if the elements of the parameter `name` refer to a type parameter that does not
    /// exist, or to a number in the place of a type.
    pub fn check(&self, name: &str, elem: &Elem) -> Result<(), String> {
        let lanes = match elem.lanes {
            Some(Lanes::Var(k)) => Some(k),
            _ => None,
        };

        for (k, is_int) in [(elem.var, false), (lanes, true)] {
            let Some(k) = k else { continue };
            let Some(g) = self.0.get(k) else {
                return Err(format!(
                    "`{name}` has the type parameter {k}, which does not exist"
                ));
            };

            if g.is_int != is_int {
                let (needs, is) = if is_int {
                    ("number", "type")
                } else {
                    ("type", "number")
                };

                return Err(format!(
                    "`{name}` needs a {needs}, but `{}` is a {is}",
                    g.name
                ));
            }
        }

        Ok(())
    }

    /// Returns the pick so far, or the default.
    pub(crate) fn guess(&self, k: usize, picks: &[Option<Pick>]) -> Option<Pick> {
        picks[k].or(self.0[k].default)
    }

    /// Notes what the parameter `name` gives to the type parameter `k`, which must be the
    /// same for all parameters.
    pub(crate) fn settle(
        &self,
        picks: &mut [Option<Pick>],
        k: usize,
        name: &str,
        pick: Pick,
    ) -> Result<(), String> {
        let g = &self.0[k];
        let known = *picks[k].get_or_insert(pick);
        if known == pick {
            return Ok(());
        }

        let lanes = if g.is_int { " lanes" } else { "" };

        Err(format!(
            "`{name}` has {pick}{lanes}, but `{}` is {known}",
            g.name
        ))
    }

    /// Returns all picks, with defaults in the gaps.
    pub fn finish(&self, picks: &[Option<Pick>]) -> Result<Vec<Pick>, String> {
        (self.0.iter().zip(picks))
            .map(|(g, &pick)| g.check(pick))
            .collect()
    }
}
