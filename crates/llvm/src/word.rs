//! Operations on bits and lanes for which processors have instructions of their own.
//!
//! LLVM finds most instructions in plain code. Here are the others: products of parts,
//! which it only finds in some shapes, and moves of lanes that depend on data.

use std::cmp::Ordering;

use llvr::{IntPred, Linkage, Type, Value, intrinsic as intr};
use yo_device::Result;
use yo_yl::{Op, Scalar, Ty, Val};

use crate::body::{Body, repeat};

/// The lanes that one mask of the table of [`Body::compress`] covers.
const PART: u32 = 8;

/// The name of that table.
const TABLE: &str = "yo.compress";

/// The most bits of a vector in one register, for those that look up lanes.
const REGISTER: u32 = 256;

/// The bits of a register of ARM, whose instruction takes up to four of them as a table.
const NEON: u32 = 128;

/// Bits.
impl<'m> Body<'m, '_> {
    /// Returns the upper half of a product without carries.
    pub(crate) fn clmul_hi(&self, x: Value<'m>, y: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = x.ty();
        let bits = ty.scalar().bits();
        let wide = self.like(ty, self.ctx.int(bits * 2));

        let [x, y] = [x, y].map(|v| b.zext(v, wide, ""));
        let all = self.call(intr::CLMUL, &[wide], &[x, y])?;
        let up = b.lshr(all, repeat(wide, bits.into()), "");

        Ok(b.trunc(up, ty, ""))
    }

    /// Adds the products of the parts of words. `args` are the operands of the kernel.
    pub(crate) fn dot(
        &self,
        op: Op,
        args: &[Val],
        [x, y, sum]: [Value<'m>; 3],
    ) -> Result<Value<'m>> {
        if !self.has("+ssse3") {
            return Ok(self.dot_plain(op, [x, y, sum]));
        }

        // Few lanes fit half a register, and more than one register has take several.
        let lanes = if x.ty().is_vector() {
            x.ty().len() as u32
        } else {
            1
        };
        let wide = lanes > 4 && self.has("+avx2");
        let part = if wide { 8 } else { 4 };

        // Whether each byte of the first operand has seven bits.
        let short = self.facts.get(args[0]).zero & 0x8080_8080 == 0x8080_8080;

        let parts: Result<Vec<Value>> = (0..lanes.div_ceil(part))
            .map(|k| {
                let args = [x, y, sum].map(|v| self.part(v, k * part, part));
                self.dot_part(op, short, args)
            })
            .collect();

        Ok(self.join(&parts?, x.ty()))
    }

    /// Multiplies the parts with code that every processor has.
    fn dot_plain(&self, op: Op, [x, y, sum]: [Value<'m>; 3]) -> Value<'m> {
        let b = &self.b;
        let ty = x.ty();
        let (count, bits) = if op == Op::SDot2 { (2, 16) } else { (4, 8) };
        let part = |v: Value<'m>, k: u64, signed: bool| {
            let by = repeat(ty, 32 - bits);
            let up = b.shl(v, repeat(ty, 32 - bits - bits * k), "");

            if signed {
                b.ashr(up, by, "")
            } else {
                b.lshr(up, by, "")
            }
        };

        (0..count).fold(sum, |sum, k| {
            let x = part(x, k, matches!(op, Op::SDot4 | Op::SDot2));
            let y = part(y, k, op != Op::UDot4);

            b.add(sum, b.mul(x, y, ""), "")
        })
    }

    /// Multiplies the parts of four or eight words with instructions of x86.
    fn dot_part(&self, op: Op, short: bool, [x, y, sum]: [Value<'m>; 3]) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = x.ty();
        let wide = ty.len() == 8;

        if self.has("+avxvnni") || self.has("+avx512vnni") && self.has("+avx512vl") {
            return self.dot_vnni(op, [x, y, sum]);
        }

        let halves = self.ctx.i16().vector(ty.len() as u32 * 2);
        let pairs = |x: Value<'m>, y: Value<'m>| {
            let name = if wide {
                "llvm.x86.avx2.pmadd.wd"
            } else {
                "llvm.x86.sse2.pmadd.wd"
            };

            self.call(name, &[], &[x, y])
        };

        if op == Op::SDot2 {
            let [x, y] = [x, y].map(|v| b.bitcast(v, halves, ""));

            return Ok(b.add(sum, pairs(x, y)?, ""));
        }

        // With seven bits in one operand, no sum of two products leaves 16 bits.
        if short && op == Op::USDot4 {
            let bytes = self.ctx.i8().vector(ty.len() as u32 * 4);
            let name = if wide {
                "llvm.x86.avx2.pmadd.ub.sw"
            } else {
                "llvm.x86.ssse3.pmadd.ub.sw.128"
            };

            let [x, y] = [x, y].map(|v| b.bitcast(v, bytes, ""));
            let out = self.call(name, &[], &[x, y])?;
            let out = pairs(out, repeat(halves, 1))?;

            return Ok(b.add(sum, out, ""));
        }

        // Every other byte, as a number of 16 bits.
        let by = repeat(halves, 8);
        let [x, y] = [(x, op == Op::SDot4), (y, op != Op::UDot4)].map(|(v, signed)| {
            let v = b.bitcast(v, halves, "");
            let up = b.shl(v, by, "");

            [up, v].map(|v| {
                if signed {
                    b.ashr(v, by, "")
                } else {
                    b.lshr(v, by, "")
                }
            })
        });

        let even = pairs(x[0], y[0])?;
        let odd = pairs(x[1], y[1])?;

        Ok(b.add(b.add(sum, even, ""), odd, ""))
    }

    /// Multiplies bytes with the instruction for it, which takes the first without and the
    /// second with a sign. Other bytes move by 128, and `128 * v` corrects the products.
    fn dot_vnni(&self, op: Op, [x, y, sum]: [Value<'m>; 3]) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = x.ty();
        let name = if ty.len() == 8 {
            "llvm.x86.avx512.vpdpbusd.256"
        } else {
            "llvm.x86.avx512.vpdpbusd.128"
        };

        if op == Op::SDot2 {
            let name = if ty.len() == 8 {
                "llvm.x86.avx512.vpdpwssd.256"
            } else {
                "llvm.x86.avx512.vpdpwssd.128"
            };
            let halves = self.ctx.i16().vector(ty.len() as u32 * 2);
            let [x, y] = [x, y].map(|v| b.bitcast(v, halves, ""));

            return self.call(name, &[], &[sum, x, y]);
        }

        let bytes = self.ctx.i8().vector(ty.len() as u32 * 4);
        let dot = |sum, x, y| {
            let [x, y] = [x, y].map(|v| b.bitcast(v, bytes, ""));
            self.call(name, &[], &[sum, x, y])
        };

        let zero = repeat(ty, 0);
        let ones = repeat(ty, 0x0101_0101);
        let signs = repeat(ty, 0x8080_8080);
        let seven = repeat(ty, 7);

        match op {
            Op::USDot4 => dot(sum, x, y),

            Op::SDot4 => {
                let more = dot(zero, ones, y)?;
                let out = dot(sum, b.xor(x, signs, ""), y)?;

                Ok(b.sub(out, b.shl(more, seven, ""), ""))
            }

            _ => {
                let less = dot(zero, x, ones)?;
                let out = dot(sum, x, b.xor(y, signs, ""))?;

                Ok(b.add(out, b.shl(less, seven, ""), ""))
            }
        }
    }
}

/// Lanes.
impl<'m> Body<'m, '_> {
    /// Returns a type with other elements and the same lanes.
    fn like(&self, ty: Type<'m>, elem: Type<'m>) -> Type<'m> {
        if ty.is_vector() {
            elem.vector(ty.len() as u32)
        } else {
            elem
        }
    }

    /// Returns the bits of an element.
    fn width(&self, elem: Type<'m>) -> u32 {
        if elem.is_int() {
            elem.bits()
        } else if elem == self.ctx.f16() {
            16
        } else if elem == self.ctx.f32() {
            32
        } else {
            64
        }
    }

    /// Returns `count` lanes from `first` on. Those that the value does not have are
    /// poison.
    fn part(&self, v: Value<'m>, first: u32, count: u32) -> Value<'m> {
        let ty = v.ty();

        if !ty.is_vector() {
            let none = ty.vector(count).poison();
            return self.b.insert_elem(none, v, self.index(0), "");
        }

        let lanes = ty.len() as u32;

        if first == 0 && count == lanes {
            return v;
        }

        // The second operand is all poison.
        let mask = self.lanes(self.ctx.i32(), (first..first + count).map(|k| k.min(lanes)));

        self.b.shuffle(v, ty.poison(), mask, "")
    }

    /// Returns a value of a type from vectors that have its lanes one after another.
    fn join(&self, parts: &[Value<'m>], to: Type<'m>) -> Value<'m> {
        let mut parts = parts.to_vec();

        while parts.len() > 1 {
            parts = (parts.chunks(2))
                .map(|pair| {
                    let lanes = pair[0].ty().len() as u32;
                    let last = pair.get(1).copied().unwrap_or(pair[0].ty().poison());
                    let mask = self.lanes(self.ctx.i32(), 0..2 * lanes);

                    self.b.shuffle(pair[0], last, mask, "")
                })
                .collect();
        }

        if to.is_vector() {
            self.part(parts[0], 0, to.len() as u32)
        } else {
            self.lane(parts[0], 0)
        }
    }

    /// Returns the width that lanes of a width are moved with, of whole bytes.
    fn whole(&self, width: u32) -> u32 {
        width.next_power_of_two().max(8)
    }

    /// Returns the lanes of a table that an index names.
    pub(crate) fn lookup(&self, table: Value<'m>, index: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;

        if !table.ty().is_vector() {
            return Ok(match index.ty().is_vector() {
                true => self.splat(table, index.ty().len() as u32),
                false => table,
            });
        }
        if !index.ty().is_vector() {
            return Ok(b.extract_elem(table, index, ""));
        }

        let lanes = table.ty().len() as u32;
        let elem = table.ty().scalar();

        let width = self.width(elem);

        if width != self.whole(width) {
            let wide = self.ctx.int(self.whole(width)).vector(lanes);
            let out = self.lookup(b.zext(table, wide, ""), index)?;

            return Ok(b.trunc(out, self.like(index.ty(), elem), ""));
        }

        let neon = self.has("+neon");
        let size = lanes.next_power_of_two();
        let own = index.ty().scalar().bits();
        let most = if neon { 4 * NEON } else { REGISTER };

        // Halves of a table that no register holds are looked up on their own.
        if size * width > most && size > 2 {
            let half = size / 2;
            let low = self.part(table, 0, half);

            if u64::from(half) > Scalar::int(own).mask() {
                return self.lookup(low, index);
            }

            let high = self.part(table, half, half);
            let rest = b.and(index, repeat(index.ty(), u64::from(half) - 1), "");
            let (low, high) = (self.lookup(low, rest)?, self.lookup(high, rest)?);
            let bit = b.and(index, repeat(index.ty(), u64::from(half)), "");
            let far = b.icmp(IntPred::Ne, bit, repeat(index.ty(), 0), "");

            return Ok(b.select(far, high, low, ""));
        }

        if neon {
            return self.lookup_bytes(table, index);
        }

        // LLVM knows the instructions if all vectors have the same shape. Version 23 fails
        // with others on processors with AVX-512.
        let table = self.part(table, 0, size);
        let count = index.ty().len() as u32;
        let shape = self.ctx.int(width).vector(size);

        let parts: Vec<Value> = (0..count.div_ceil(size))
            .map(|k| {
                // Lanes that nobody reads repeat others.
                let from = (0..size).map(|j| (k * size + j) % count);
                let from = self.lanes(self.ctx.i32(), from);
                let index = b.shuffle(index, index.ty().poison(), from, "");
                let index = self.resize_index(index, shape);

                let mut out = table.ty().poison();

                for j in 0..size {
                    let at = b.extract_elem(index, self.index(j), "");
                    let one = b.extract_elem(table, at, "");
                    out = b.insert_elem(out, one, self.index(j), "");
                }

                out
            })
            .collect();

        Ok(self.join(&parts, self.like(index.ty(), elem)))
    }

    /// Returns an index, which is within its table, as lanes of another width.
    fn resize_index(&self, index: Value<'m>, to: Type<'m>) -> Value<'m> {
        let (old, new) = (index.ty().scalar().bits(), to.scalar().bits());

        match old.cmp(&new) {
            Ordering::Less => self.b.zext(index, to, ""),
            Ordering::Equal => index,
            Ordering::Greater => self.b.trunc(index, to, ""),
        }
    }

    /// Returns the lanes of a table in at most four registers that an index names, on ARM.
    ///
    /// Its instruction moves bytes, so lanes of every width become bytes. LLVM 23 makes
    /// code that reads and writes wrong places of the plain form, or goes through memory.
    fn lookup_bytes(&self, table: Value<'m>, index: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;
        let i8 = self.ctx.i8();
        let elem = table.ty().scalar();
        let count = index.ty().len() as u32;
        let bytes = self.width(elem) / 8;

        // The table has one, two or four registers.
        let step = NEON / 8 / bytes;
        let regs = (table.ty().len() as u32).next_power_of_two().div_ceil(step);
        let name = format!("llvm.aarch64.neon.tbl{regs}");
        let tables: Vec<Value> = (0..regs)
            .map(|k| {
                let one = self.part(table, k * step, step);
                b.bitcast(one, i8.vector(NEON / 8), "")
            })
            .collect();

        // Each lane becomes the numbers of its bytes.
        let all = i8.vector(count * bytes);
        let index = self.resize_index(index, i8.vector(count));
        let from = self.lanes(self.ctx.i32(), (0..count * bytes).map(|k| k / bytes));
        let index = b.shuffle(index, index.ty().poison(), from, "");
        let index = b.mul(index, repeat(all, bytes.into()), "");
        let within = self.lanes(i8, (0..count * bytes).map(|k| k % bytes));
        let index = b.add(index, within, "");

        let lanes = if count * bytes <= 8 { 8 } else { 16 };
        let parts: Result<Vec<Value>> = (0..(count * bytes).div_ceil(lanes))
            .map(|k| {
                let index = self.part(index, k * lanes, lanes);
                let args = [&tables[..], &[index]].concat();

                self.call(&name, &[i8.vector(lanes)], &args)
            })
            .collect();
        let out = self.join(&parts?, all);

        Ok(b.bitcast(out, elem.vector(count), ""))
    }

    /// Returns how much memory [`Body::compress`] needs for a type, in bytes.
    pub(crate) fn compress_bytes(&self, ty: Ty) -> u32 {
        let width = self.whole(self.width(self.ty(ty).scalar()));
        let step = self.compress_step(width);

        if ty.lanes() > step {
            // A store after the last lane has a whole part.
            (ty.lanes() + step) * width / 8
        } else {
            0
        }
    }

    /// Returns whether the processor has an instruction for lanes of a width.
    fn compresses(&self, width: u32) -> bool {
        match width {
            32 | 64 => self.has("+avx512f"),
            8 | 16 => self.has("+avx512vbmi2"),
            _ => false,
        }
    }

    /// Returns how many lanes of a width are compressed at once.
    fn compress_step(&self, width: u32) -> u32 {
        if self.compresses(width) {
            512 / width
        } else {
            PART
        }
    }

    /// Moves the lanes where a mask is true to the front, before zeros.
    pub(crate) fn compress(&self, v: Value<'m>, mask: Value<'m>) -> Result<Value<'m>> {
        let b = &self.b;
        let ty = v.ty();

        if !ty.is_vector() {
            return Ok(b.select(mask, v, ty.null(), ""));
        }

        let (elem, lanes) = (ty.scalar(), ty.len() as u32);
        let width = self.width(elem);

        if width != self.whole(width) {
            let wide = self.ctx.int(self.whole(width)).vector(lanes);
            let out = self.compress(b.zext(v, wide, ""), mask)?;

            return Ok(b.trunc(out, ty, ""));
        }

        let step = self.compress_step(width);
        let part = |first: u32, count: u32| -> Result<[Value<'m>; 2]> {
            // Lanes of the mask behind the last one are false.
            let from = (first..first + count).map(|k| k.min(lanes));
            let from = self.lanes(self.ctx.i32(), from);
            let mask = b.shuffle(mask, mask.ty().null(), from, "");

            self.compress_part(self.part(v, first, count), mask)
        };

        if lanes <= step {
            // Shorter registers are enough for few lanes if the processor can use them.
            // LLVM 23 crashes with some vectors that do not fill one.
            let short = self.compresses(width) && self.has("+avx512vl");
            let count = if short {
                lanes.next_power_of_two().max(128 / width)
            } else {
                step
            };
            let [out, _] = part(0, count)?;

            return Ok(self.part(out, 0, lanes));
        }

        // Each part goes behind the lanes of those before it, over their zeros. LLVM 23
        // would do the same for a vector of several registers, but with stores that need
        // an aligned place.
        let room = self.room.expect("it was reserved");
        b.store(ty.null(), room);

        let i32 = self.ctx.i32();
        let mut at = i32.val(0);

        for first in (0..lanes).step_by(step as usize) {
            let [out, count] = part(first, step)?;
            let to = b.inbounds_gep(elem, room, &[b.zext(at, self.ctx.i64(), "")], "");
            let new = b.store(out, to);
            new.set_align(width / 8);
            at = b.add(at, count, "");
        }

        Ok(b.load(ty, room, ""))
    }

    /// Compresses the lanes of one register, and counts those that the mask selects.
    /// Without an instruction for it, there are eight of them.
    fn compress_part(&self, v: Value<'m>, mask: Value<'m>) -> Result<[Value<'m>; 2]> {
        let b = &self.b;
        let ty = v.ty();

        if self.compresses(self.width(ty.scalar())) {
            // A register has at most 64 lanes.
            let (i32, i64) = (self.ctx.i32(), self.ctx.i64());
            let bits = b.bitcast(mask, self.ctx.int(ty.len() as u32), "");
            let bits = if ty.len() < 64 {
                b.zext(bits, i64, "")
            } else {
                bits
            };
            let count = self.call(intr::CTPOP, &[i64], &[bits])?;

            let name = intr::EXPERIMENTAL_VECTOR_COMPRESS;
            let out = self.call(name, &[ty], &[v, mask, ty.null()])?;

            return Ok([out, b.trunc(count, i32, "")]);
        }

        let (i8, i32) = (self.ctx.i8(), self.ctx.i32());
        let bits = b.bitcast(mask, i8, "");
        let wide = b.zext(bits, i32, "");
        let count = self.call(intr::CTPOP, &[i32], &[wide])?;

        let table = self.table();
        let at = b.zext(bits, self.ctx.i64(), "");
        let row = i8.vector(PART);
        let from = b.inbounds_gep(row, table, &[at], "");
        let from = b.load(row, from, "");

        // Lanes without a source have the number of one that does not exist.
        let some = b.icmp(IntPred::Ult, from, repeat(row, PART.into()), "");
        let from = b.and(from, repeat(row, u64::from(PART) - 1), "");
        let out = self.lookup(v, from)?;
        let out = b.select(some, out, v.ty().null(), "");

        Ok([out, count])
    }

    /// Returns the table with the source of each lane for every mask of eight lanes.
    fn table(&self) -> Value<'m> {
        if let Some(table) = self.module.global(TABLE) {
            return *table;
        }

        let i8 = self.ctx.i8();
        let rows: Vec<Value> = (0..1u32 << PART)
            .map(|mask| {
                let mut row: Vec<u32> = (0..PART).filter(|k| mask >> k & 1 == 1).collect();
                row.resize(PART as usize, PART);

                self.lanes(i8, row.into_iter())
            })
            .collect();
        let rows = i8.vector(PART).const_array(&rows);

        let table = self.module.add_global(TABLE, rows.ty(), 0);
        table.set_init(Some(rows));
        table.set_constant(true);
        table.set_linkage(Linkage::Private);
        table.set_align(64);

        *table
    }
}
