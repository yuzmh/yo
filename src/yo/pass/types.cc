/* types.cc - Refuse types without instructions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Yo does not imitate types that a device has no instructions for.  A kernel
   that computes with one is an error.  Memory consists of bits, so that
   every device can store, load and choose elements of all types, and yo.bits
   gives their bits.  */

#include "ir/ir.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/TypeUtilities.h"
#include "pass/pass.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return whether TARGET converts the small float T from and to F32.  */
bool
converts (const yo_target_t &target, Type t)
{
    StringRef chip = target.cpu;

    /* The conversions came with these two lines of accelerators.  */
    if (!target.isgpu)
        return false;

    if (chip.starts_with ("gfx94"))
        return isa<Float8E5M2FNUZType, Float8E4M3FNUZType> (t);

    return chip.starts_with ("gfx95")
           && isa<Float8E5M2Type, Float8E4M3FNType> (t);
}

/* Return whether TARGET has instructions for sums and products of T.  */
bool
computes (const yo_target_t &target, Type t)
{
    llvm::Triple triple (target.triple);

    if (t.isF80 ())
        return !target.isgpu && triple.isX86 ();

    if (t.isF128 ())
        return triple.isSystemZ ()
               || (triple.isPPC64 ()
                   && StringRef (target.features).contains ("+float128"));

    return !is_small_float (t);
}

/* Return whether OP is a function that a processor gets from the C
   library, and that a GPU only has for smaller floats.  */
bool
is_math_function (Operation *op)
{
    return isa<ExpOp, Exp2Op, Expm1Op, LogOp, Log2Op, Log10Op, Log1pOp, SinOp,
               CosOp, TanOp, AsinOp, AcosOp, AtanOp, SinhOp, CoshOp, TanhOp,
               AsinhOp, AcoshOp, AtanhOp, ErfOp, ErfcOp, CbrtOp, PowOp,
               Atan2Op> (op);
}

}

bool
is_supported (const yo_target_t &target, Type t)
{
    return computes (target, t) || (is_small_float (t) && converts (target, t));
}

/* Check that TARGET can run OP with numbers of type T.  */
static LogicalResult
check (Operation *op, Type t, const yo_target_t &target)
{
    if (is_small_float (t) && !isa<CastOp> (op))
        return op->emitError ("only casts compute with ") << t << "; cast it";

    if (!is_supported (target, t))
        return op->emitError ("this device has no instructions for ") << t;

    if (target.isgpu && t.isF64 () && is_math_function (op))
        return op->emitError ("the GPU cannot compute this function with F64");

    return success ();
}

LogicalResult
check_types (ModuleOp mod, const yo_target_t &target)
{
    WalkResult done = mod.walk (
        [&] (Operation *op)
        {
            if (!isa<Elementwise, ReduceOp, UpdateOp> (op)
                || isa<SelectOp, BitsOp> (op))
                return WalkResult::advance ();

            /* Without an operation, an update only stores.  */
            if (auto update = dyn_cast<UpdateOp> (op);
                update && !update.getKind ())
                return WalkResult::advance ();

            for (Type t : llvm::concat<const Type> (
                     llvm::to_vector (op->getOperandTypes ()),
                     llvm::to_vector (op->getResultTypes ())))
            {
                if (failed (check (op, getElementTypeOrSelf (t), target)))
                    return WalkResult::interrupt ();
            }

            return WalkResult::advance ();
        });

    return failure (done.wasInterrupted ());
}

}
