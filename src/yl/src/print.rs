//! The textual form.

use std::fmt::{self, Formatter, Write as _};

use crate::{
    Blk, Class, Flags, Func, Op, ParamKind, Scalar, Ty, Val,
    fold::{sext, to_f64},
};

/// The names of the integer flags, from the lowest bit on.
const INT: [&str; 4] = ["nsw", "nuw", "exact", "disjoint"];

/// The names of the floating-point flags, from the lowest bit on.
const REAL: [&str; 7] = ["nnan", "ninf", "nsz", "arcp", "contract", "reassoc", "afn"];

impl fmt::Display for Func {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "kernel {}(", self.name)?;

        for (k, param) in self.params.iter().enumerate() {
            write!(f, "{}%{k} {}: ", comma(k), param.name)?;

            match param.kind {
                ParamKind::Ptr {
                    access,
                    noalias,
                    align,
                } => {
                    write!(f, "ptr<{}> {access:?} align {align}", param.elem)?;

                    if noalias {
                        f.write_str(" noalias")?;
                    }
                }

                ParamKind::Scalar { range } => {
                    write!(f, "{}", param.elem)?;

                    if let Some((min, max)) = range {
                        write!(f, " in {min}..={max}")?;
                    }
                }
            }
        }

        f.write_char(')')?;

        if self.threads > 1 {
            write!(f, " threads {}", self.threads)?;
        }

        f.write_str(" {\n")?;
        self.write_block(f, Blk::ENTRY, 1)?;
        f.write_char('}')
    }
}

/// Returns what stands before the item `k` of a list.
fn comma(k: usize) -> &'static str {
    if k == 0 { "" } else { ", " }
}

impl Func {
    fn write_block(&self, f: &mut Formatter<'_>, b: Blk, depth: usize) -> fmt::Result {
        for &v in &self.block(b).insts {
            write!(f, "{:1$}", "", depth * 2)?;
            self.write_inst(f, v, depth)?;
            f.write_char('\n')?;
        }

        Ok(())
    }

    fn write_inst(&self, f: &mut Formatter<'_>, v: Val, depth: usize) -> fmt::Result {
        let inst = self.inst(v);
        let args = self.inst_args(inst);
        let results = self.results(v);

        if results.len() > 0 {
            for (k, r) in results.enumerate() {
                write!(f, "{}%{}", comma(k), r.0)?;
            }

            f.write_str(" = ")?;
        } else if inst.ty != Ty::VOID {
            write!(f, "%{} = ", v.0)?;
        }

        f.write_str(inst.op.name())?;

        let flags: &[&str] = match inst.op {
            Op::Loop => &["parallel"],
            Op::Load | Op::LoadMask => &["invariant"],
            Op::Store | Op::StoreMask => &["stream"],
            op if op.has(Class::INT) => &INT,
            _ => &REAL,
        };

        if inst.flags == Flags::FAST && flags == REAL {
            f.write_str(".fast")?;
        } else {
            for (k, name) in flags.iter().enumerate() {
                if inst.flags.0 >> k & 1 == 1 {
                    write!(f, ".{name}")?;
                }
            }
        }

        // The small immediate belongs to the operation.
        match inst.op {
            Op::Reduce | Op::Scan | Op::Atomic | Op::SubReduce | Op::SubScan => {
                write!(f, ".{}", inst.monoid().name())?;
            }

            Op::GroupId | Op::Grid => write!(f, ".{}", inst.sub)?,
            Op::Alloc => write!(f, " {} x {}", inst.imm(), Scalar::from_code(inst.sub))?,
            _ => {}
        }

        for (k, &a) in args.iter().enumerate() {
            f.write_str(if k == 0 { " " } else { ", " })?;
            self.write_val(f, a)?;
        }

        // The large one belongs to the operands.
        match inst.op {
            Op::Extract | Op::Insert => write!(f, ", #{}", inst.imm())?,
            Op::Reduce if self.ty(args[0]).is_tile() => write!(f, ", axes {:#b}", inst.imm())?,
            Op::Permute => write!(f, ", axes {:#x}", inst.imm())?,
            _ => {}
        }

        if inst.ty != Ty::VOID {
            f.write_str(" : ")?;
            self.write_ty(f, inst.ty)?;
        }

        for (k, b) in inst.blocks().enumerate() {
            f.write_str(if k == 0 { " (" } else { " else (" })?;

            for (k, p) in self.block(b).params().enumerate() {
                write!(f, "{}%{}: ", comma(k), p.0)?;
                self.write_ty(f, self.ty(p))?;
            }

            f.write_str(") {\n")?;
            self.write_block(f, b, depth + 1)?;
            write!(f, "{:1$}}}", "", depth * 2)?;
        }

        Ok(())
    }

    /// Writes the name of a value, or the number if it is a constant.
    fn write_val(&self, f: &mut Formatter<'_>, v: Val) -> fmt::Result {
        let elem = self.ty(v).elem();

        match self.bits(v) {
            Some(bits) if elem.is_float() => write!(f, "{:?}", to_f64(elem, bits)),
            Some(bits) if elem == Scalar::BOOL => write!(f, "{}", bits == 1),
            Some(bits) => write!(f, "{}", sext(elem, bits)),
            None => write!(f, "%{}", v.0),
        }
    }

    /// Writes a type, with the extents if it is a tile.
    fn write_ty(&self, f: &mut Formatter<'_>, ty: Ty) -> fmt::Result {
        if !ty.is_tile() {
            return write!(f, "{ty:?}");
        }

        f.write_char('[')?;

        for d in self.shape(ty).dims() {
            write!(f, "{d}x")?;
        }

        write!(f, "{}]", ty.elem())
    }
}
