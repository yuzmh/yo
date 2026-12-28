/* far.cc - Stores past the caches.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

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

namespace yo
{

namespace
{

/* On functions of LLVM: the results are too large for the caches.  */
constexpr llvm::StringLiteral is_far = "yo.far";

/* Return whether X only tells the processor to load something early.  */
bool
is_prefetch (const llvm::Instruction &x)
{
    auto *call = dyn_cast<llvm::IntrinsicInst> (&x);

    return call && call->getIntrinsicID () == llvm::Intrinsic::prefetch;
}

/* Return the last pointer of BODY, which has the results of the step, or
   null.  */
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

/* Write the results of BODY past the caches.  This only pays if nothing in
   the step reads them.  */
void
change_stores (llvm::Function &body)
{
    if (reads_results (body))
        return;

    llvm::Argument *out = get_results (body);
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

}

/* Mark BODY, which comes from FUNC, if its results are too large for the caches
   of TARGET.  If only the launch knows this, add a marked copy instead, and let
   the caller of BODY choose.  */
void
add_far_copy (llvm::Function &body, Operation *func, const yo_target_t &target)
{
    llvm::Argument *out = get_results (body);

    if (!target.l3 || !out)
        return;

    /* The lengths of an argument are numbers, or ~I for argument I.  */
    auto step = cast<LLVM::LLVMFuncOp> (func);
    auto get_shape = [&] (unsigned i) -> ArrayRef<int64_t>
    {
        auto shape = step.getArgAttrOfType<DenseI64ArrayAttr> (i, mark::shape);

        return shape ? shape.asArrayRef () : ArrayRef<int64_t> ();
    };

    auto *call = cast<llvm::CallInst> (*body.user_begin ());

    llvm::IRBuilder<> b (call);
    llvm::Value *all = b.getInt64 (0), *bytes = nullptr;

    /* Without known lengths, what can be accessed is one element.  */
    for (llvm::Argument &arg : body.args ())
    {
        if (!arg.getType ()->isPointerTy ())
            continue;

        bytes = b.getInt64 (arg.getDereferenceableBytes ());

        for (int64_t n : get_shape (arg.getArgNo ()))
            bytes = b.CreateMul (bytes, n < 0 ? call->getArgOperand (~n)
                                              : b.getInt64 (n));

        all = b.CreateAdd (all, bytes);
    }

    /* Results of so many bytes are too large for the caches, together with all
       that a step reads.  Without stores past them, the processor would read
       the old contents of each line first.  */
    llvm::Value *is_large
        = b.CreateAnd (b.CreateICmpUGE (all, b.getInt64 (2 * target.l3)),
                       b.CreateICmpUGE (bytes, b.getInt64 (target.l3 / 2)));

    if (auto *known = dyn_cast<llvm::ConstantInt> (is_large))
    {
        if (known->isOne ())
            body.addFnAttr (is_far);

        return;
    }

    constexpr int64_t line = 64;
    int64_t element = out->getDereferenceableBytes ();
    ArrayRef<int64_t> shape = get_shape (out->getArgNo ());
    int64_t row = shape.empty () ? 0 : shape.back ();

    if (reads_results (body)
        || (row && (line % element || (row > 0 && row * element % line))))
        return;

    llvm::ValueToValueMapTy map;
    llvm::Function *far = llvm::CloneFunction (&body, map);

    far->setName (body.getName () + ".far");
    far->addFnAttr (is_far);

    if (row < 0)
    {
        /* Rows of whole lines keep their stores aligned.  */
        uint64_t rest = line / element - 1;
        llvm::Argument *length = far->getArg (~row);

        is_large = b.CreateAnd (
            is_large,
            b.CreateIsNull (b.CreateAnd (call->getArgOperand (~row), rest)));

        llvm::IRBuilder<> start (
            &*far->getEntryBlock ().getFirstInsertionPt ());

        llvm::Value *whole = start.CreateAnd (length, ~rest);

        length->replaceUsesWithIf (whole, [&] (llvm::Use &x)
                                   { return x.getUser () != whole; });
    }

    llvm::Instruction *then = nullptr, *rest = nullptr;

    llvm::SplitBlockAndInsertIfThenElse (is_large, call, &then, &rest);
    auto *other = cast<llvm::CallInst> (call->clone ());

    other->setCalledFunction (far);
    other->insertBefore (then->getIterator ());
    call->moveBefore (rest->getIterator ());
}

/* Change the functions of MOD that are marked.  */
void
write_past_caches (llvm::Module &mod)
{
    for (llvm::Function &f : mod)
    {
        if (f.hasFnAttribute (is_far))
            change_stores (f);
    }
}

}
