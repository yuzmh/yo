/* far.cc - Stores past the caches.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "pass/pass.h"

using namespace mlir;
using namespace yo;

namespace
{

bool
is_prefetch (const llvm::Instruction &x)
{
    auto *call = dyn_cast<llvm::IntrinsicInst> (&x);

    return call && call->getIntrinsicID () == llvm::Intrinsic::prefetch;
}

/* The results of a step are its last pointer.  */
llvm::Argument *
get_results (llvm::Function &body)
{
    llvm::Argument *out = nullptr;

    for (llvm::Argument &arg : body.args ())
    {
        if (arg.getType ()->isPointerTy ())
            out = &arg;
    }

    return out;
}

/* Return whether BODY reads its results, or may do so.  */
bool
reads_results (llvm::Function &body)
{
    llvm::Argument *out = get_results (body);

    return llvm::any_of (
        llvm::instructions (body),
        [&] (llvm::Instruction &x)
        {
            if (!x.mayReadFromMemory () || is_prefetch (x))
                return false;

            const llvm::Value *from = llvm::getLoadStorePointerOperand (&x);

            return !from || llvm::getUnderlyingObject (from) == out;
        });
}

/* Results of so many bytes are too large for the caches, together with all
   that a step reads.  Without them, the processor would read the old
   contents of each line first.  */
uint64_t
get_far_bytes (const yo_target_t &target)
{
    return target.l3 / 2;
}

uint64_t
get_all_far_bytes (const yo_target_t &target)
{
    return 2 * target.l3;
}

/* Return whether the known lengths of BODY are too large for the caches.  */
bool
is_far (llvm::Function &body, const yo_target_t &target)
{
    uint64_t all = 0;

    for (llvm::Argument &arg : body.args ())
    {
        if (arg.getType ()->isPointerTy ())
            all += arg.getDereferenceableBytes ();
    }

    llvm::Argument *out = get_results (body);

    return target.l3 && out && all >= get_all_far_bytes (target)
           && out->getDereferenceableBytes () >= get_far_bytes (target);
}

/* Write the results of BODY past the caches.  This only pays if nothing in
   the step reads them.  */
void
change_stores (llvm::Function &body)
{
    llvm::Argument *out = get_results (body);

    if (reads_results (body))
        return;

    SmallVector<llvm::StoreInst *> stores;

    for (llvm::Instruction &x : llvm::instructions (body))
    {
        auto *store = dyn_cast<llvm::StoreInst> (&x);

        if (!store
            || llvm::getUnderlyingObject (store->getPointerOperand ()) != out)
            continue;

        auto *ty = dyn_cast<llvm::FixedVectorType> (
            store->getValueOperand ()->getType ());

        uint64_t size = ty ? ty->getPrimitiveSizeInBits () / 8 : 0;

        if (store->isSimple () && size >= 16 && store->getAlign () >= size)
            stores.push_back (store);
    }

    if (stores.empty ())
        return;

    llvm::LLVMContext &c = body.getContext ();

    llvm::IRBuilder<> b (c);
    auto *mark
        = llvm::MDNode::get (c, llvm::ConstantAsMetadata::get (b.getInt32 (1)));

    for (llvm::StoreInst *store : stores)
        store->setMetadata (llvm::LLVMContext::MD_nontemporal, mark);

    /* Other threads must see these before the end of the step.  */
    for (llvm::BasicBlock &block : body)
    {
        if (isa<llvm::ReturnInst> (block.getTerminator ()))
        {
            b.SetInsertPoint (block.getTerminator ());
            b.CreateIntrinsic (llvm::Intrinsic::x86_sse_sfence, {});
        }
    }
}

/* The lengths of a tensor that a step has as an argument: numbers, or ~I
   for argument I.  */
using argument_shape = std::pair<unsigned, SmallVector<int64_t>>;

/* Return the dynamic shapes among the arguments of FUNC.  */
SmallVector<argument_shape>
find_shapes (LLVM::LLVMFuncOp func)
{
    SmallVector<argument_shape> shapes;

    for (unsigned i = 0; i < func.getNumArguments (); ++i)
    {
        if (auto shape
            = func.getArgAttrOfType<DenseI64ArrayAttr> (i, mark::shape))
            shapes.push_back ({ i, llvm::to_vector (shape.asArrayRef ()) });
    }

    return shapes;
}

}

void
yo::add_far_copy (llvm::Function &body, Operation *func,
                  const yo_target_t &target)
{
    llvm::Argument *out = get_results (body);

    if (!target.l3 || !out || reads_results (body))
        return;

    SmallVector<argument_shape> shapes
        = find_shapes (cast<LLVM::LLVMFuncOp> (func));

    const auto *results
        = llvm::find_if (shapes, [&] (const argument_shape &x)
                         { return x.first == out->getArgNo (); });

    if (results == shapes.end ())
        return;

    /* Without known lengths, what can be accessed is one element.  */
    constexpr uint64_t line = 64;
    uint64_t element = out->getDereferenceableBytes ();
    int64_t row = results->second.back ();

    if (!element || line % element
        || (row >= 0 && uint64_t (row) * element % line))
        return;

    auto *call = cast<llvm::CallInst> (*body.user_begin ());

    llvm::IRBuilder<> b (call);
    llvm::Value *all = b.getInt64 (0), *bytes = nullptr;

    for (llvm::Argument &arg : body.args ())
    {
        if (!arg.getType ()->isPointerTy ())
            continue;

        llvm::Value *size = b.getInt64 (arg.getDereferenceableBytes ());

        for (const argument_shape &x : shapes)
        {
            if (x.first != arg.getArgNo ())
                continue;

            for (int64_t n : x.second)
                size = b.CreateMul (size,
                                    n < 0 ? call->getArgOperand (unsigned (~n))
                                          : b.getInt64 (uint64_t (n)));
        }

        all = b.CreateAdd (all, size);

        if (&arg == out)
            bytes = size;
    }

    llvm::Value *is_large = b.CreateAnd (
        b.CreateICmpUGE (all, b.getInt64 (get_all_far_bytes (target))),
        b.CreateICmpUGE (bytes, b.getInt64 (get_far_bytes (target))));

    llvm::ValueToValueMapTy map;
    llvm::Function *far = llvm::CloneFunction (&body, map);

    far->setName (body.getName () + ".far");

    if (row < 0)
    {
        uint64_t rest = line / element - 1;
        llvm::Value *length = call->getArgOperand (unsigned (~row));

        is_large = b.CreateAnd (is_large,
                                b.CreateIsNull (b.CreateAnd (length, rest)));

        llvm::Argument *arg = far->getArg (unsigned (~row));

        llvm::IRBuilder<> start (
            &*far->getEntryBlock ().getFirstInsertionPt ());

        llvm::Value *whole = start.CreateAnd (arg, ~rest);

        arg->replaceUsesWithIf (whole, [&] (llvm::Use &x)
                                { return x.getUser () != whole; });
    }

    llvm::Instruction *then = nullptr, *rest = nullptr;

    llvm::SplitBlockAndInsertIfThenElse (is_large, call, &then, &rest);
    auto *other = cast<llvm::CallInst> (call->clone ());

    other->setCalledFunction (far);
    other->insertBefore (then->getIterator ());
    call->moveBefore (rest->getIterator ());
}

void
yo::write_past_caches (llvm::Module &mod, const yo_target_t &target)
{
    for (llvm::Function &f : mod)
    {
        if (f.getName ().ends_with (".body.far")
            || (f.getName ().ends_with (".body") && is_far (f, target)))
            change_stores (f);
    }
}
