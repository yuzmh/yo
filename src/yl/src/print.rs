//! The textual form.

use std::fmt::{self, Write as _};

use crate::{Blk, Class, Flags, Func, Op, ParamKind, Scalar, Ty, Val, fold::to_f64};

const INT: [&str; 4] = ["nsw", "nuw", "exact", "disjoint"];
const REAL: [&str; 7] = ["nnan", "ninf", "nsz", "arcp", "contract", "reassoc", "afn"];

impl Func {
    fn write_ty(&self, f: &mut fmt::Formatter<'_>, ty: Ty) -> fmt::Result {
        if !ty.is_tile() {
            return write!(f, "{ty:?}");
        }
        f.write_char('[')?;
        for d in self.shape(ty).dims() {
            write!(f, "{d}x")?;
        }
        write!(f, "{}]", ty.elem())
    }

    fn write_val(&self, f: &mut fmt::Formatter<'_>, v: Val) -> fmt::Result {
        let inst = self.inst(v);
        match inst.bits() {
            Some(bits) if inst.ty.elem().is_float() => {
                write!(f, "{:?}", to_f64(inst.ty.elem(), bits))
            }
            Some(bits) if inst.ty.elem() == Scalar::BOOL => write!(f, "{}", bits == 1),
            Some(bits) => write!(f, "{}", crate::fold::sext(inst.ty.elem(), bits)),
            None => write!(f, "%{}", v.0),
        }
    }

    fn write_list(&self, f: &mut fmt::Formatter<'_>, vals: &[Val]) -> fmt::Result {
        for (k, &v) in vals.iter().enumerate() {
            f.write_str(if k == 0 { "" } else { ", " })?;
            self.write_val(f, v)?;
        }

        Ok(())
    }

    fn write_block(&self, f: &mut fmt::Formatter<'_>, b: Blk, depth: usize) -> fmt::Result {
        for &v in &self.block(b).insts {
            write!(f, "{:1$}", "", depth * 2)?;
            self.write_inst(f, v, depth)?;
            f.write_char('\n')?;
        }

        Ok(())
    }

    fn write_inst(&self, f: &mut fmt::Formatter<'_>, v: Val, depth: usize) -> fmt::Result {
        let inst = self.inst(v);
        let results: Vec<Val> = self.results(v).collect();
        if !results.is_empty() {
            self.write_list(f, &results)?;
            f.write_str(" = ")?;
        } else if inst.ty != Ty::VOID {
            write!(f, "%{} = ", v.0)?;
        }
        f.write_str(inst.op.name())?;

        let names: &[&str] = match inst.op {
            Op::Loop => &["parallel"],
            Op::Load | Op::LoadMask => &["invariant"],
            op if op.has(Class::INT) => &INT,
            _ => &REAL,
        };
        if inst.flags == Flags::FAST && names.len() == REAL.len() {
            f.write_str(".fast")?;
        } else {
            for (k, name) in names.iter().enumerate() {
                if inst.flags.0 >> k & 1 == 1 {
                    write!(f, ".{name}")?;
                }
            }
        }
        match inst.op {
            Op::Reduce | Op::Scan | Op::Atomic | Op::SubReduce | Op::SubScan => {
                write!(f, ".{}", inst.monoid().name())?;
            }
            Op::GroupId | Op::Grid => write!(f, ".{}", inst.sub)?,
            Op::Alloc => write!(f, " {} x {}", inst.imm(), Scalar::from_code(inst.sub))?,
            _ => {}
        }
        if inst.arg_count() > 0 {
            f.write_char(' ')?;
            self.write_list(f, self.inst_args(inst))?;
        }
        match inst.op {
            Op::Extract | Op::Insert => write!(f, ", #{}", inst.imm())?,
            Op::Reduce if self.ty(self.args(v)[0]).is_tile() => {
                write!(f, ", axes {:#b}", inst.imm())?;
            }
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
                write!(f, "{}%{}: ", if k == 0 { "" } else { ", " }, p.0)?;
                self.write_ty(f, self.ty(p))?;
            }
            f.write_str(") {\n")?;
            self.write_block(f, b, depth + 1)?;
            write!(f, "{:1$}}}", "", depth * 2)?;
        }

        Ok(())
    }
}

impl fmt::Display for Func {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kernel {}(", self.name)?;
        for (k, p) in self.params.iter().enumerate() {
            let sep = if k == 0 { "" } else { ", " };
            write!(f, "{sep}%{k} {}: ", p.name)?;
            match p.kind {
                ParamKind::Ptr {
                    access,
                    noalias,
                    align,
                } => {
                    write!(f, "ptr<{}> {access:?} align {align}", p.elem)?;
                    if noalias {
                        f.write_str(" noalias")?;
                    }
                }
                ParamKind::Scalar { range } => {
                    write!(f, "{}", p.elem)?;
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
