/* types.cc - Refuse types without instructions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Yo does not imitate types that a device has no instructions for.  A kernel
   that computes with one is an error.  Memory consists of bits, so that
   every device can store, load and choose elements of all types, and yo.bits
   gives their bits.  Only F80 is unknown to the compilers of other chips.  */

#include "ir/ir.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/TypeUtilities.h"
#include "pass/pass.h"

using namespace mlir;

namespace yo
{

bool
is_supported (const yo_target_t &target, Type t)
{
    llvm::Triple triple (target.triple);
    StringRef chip = target.cpu, features = target.features;

    if (t.isF80 ())
        return triple.isX86 ();

    if (t.isF128 ())
        return triple.isSystemZ () || features.contains ("+float128");

    /* The conversions came with these two lines of accelerators.  */
    if (isa<Float8E5M2FNUZType, Float8E4M3FNUZType> (t))
        return chip.starts_with ("gfx94");

    if (isa<Float8E5M2Type, Float8E4M3FNType> (t))
        return chip.starts_with ("gfx95");

    return !is_small_float (t);
}

/* Check that TARGET can run OP with numbers of type T.  */
static LogicalResult
check (Operation *op, Type t, const yo_target_t &target)
{
    if (is_small_float (t) && !isa<CastOp> (op))
        return op->emitError ("only casts compute with ") << t << "; cast it";

    if (!is_supported (target, t))
        return op->emitError ("this device has no instructions for ") << t;

    auto each = dyn_cast<Elementwise> (op);

    if (target.isgpu && t.isF64 () && each && each.cost () >= math_cost)
        return op->emitError ("the GPU cannot compute this function with F64");

    return success ();
}

LogicalResult
check_types (ModuleOp mod, const yo_target_t &target)
{
    WalkResult done = mod.walk (
        [&] (Operation *op)
        {
            /* Without a kind, an update only stores.  */
            auto update = dyn_cast<UpdateOp> (op);
            bool computes = update ? bool (update.getKind ())
                                   : isa<Elementwise, ReduceOp> (op);

            if (isa<SelectOp, BitsOp> (op))
                computes = false;

            SmallVector<Type> types (op->getOperandTypes ());

            llvm::append_range (types, op->getResultTypes ());

            for (Type t : types)
            {
                t = getElementTypeOrSelf (t);

                if ((computes || t.isF80 ()) && failed (check (op, t, target)))
                    return WalkResult::interrupt ();
            }

            return WalkResult::advance ();
        });

    return failure (done.wasInterrupted ());
}

}
