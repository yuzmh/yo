/* wrap.cc - Functions that the device calls.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   - On processors, it is a function of C: void step (void *const *slots,
       const int64_t *numbers, int64_t first, int64_t last).
     - On GPUs, it is a kernel with the slots and numbers as arguments, and the
       number of the work item is the unit.  */

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "pass/pass.h"

using llvm::SmallVector;

namespace yo
{

/* Create the function that a processor calls for BODY.  */
void
wrap_for_cpu (llvm::Function &body, const std::string &name)
{
    llvm::LLVMContext &c = body.getContext ();
    llvm::Type *ptr = llvm::PointerType::get (c, 0);
    llvm::Type *i64 = llvm::Type::getInt64Ty (c);
    auto *ty = llvm::FunctionType::get (llvm::Type::getVoidTy (c),
                                        { ptr, ptr, i64, i64 }, false);

    auto *func = llvm::Function::Create (ty, llvm::Function::ExternalLinkage,
                                         name, body.getParent ());

    llvm::IRBuilder<> b (llvm::BasicBlock::Create (c, "", func));

    SmallVector<llvm::Value *> args;
    unsigned slots = 0, numbers = 0;
    unsigned count = unsigned (body.arg_size ());

    for (unsigned i = 0; i < count - 2; i++)
    {
        llvm::Type *t = body.getArg (i)->getType ();
        bool is_slot = t->isPointerTy ();
        llvm::Value *from = b.CreateConstInBoundsGEP1_64 (
            t, func->getArg (is_slot ? 0 : 1), is_slot ? slots++ : numbers++);

        args.push_back (b.CreateLoad (t, from));
    }

    args.push_back (func->getArg (2));
    args.push_back (func->getArg (3));

    b.CreateCall (&body, args);
    b.CreateRetVoid ();

    /* What is known about the pointers is only written at the body.  */
    body.addFnAttr (llvm::Attribute::NoInline);
}

/* Create the kernel of a GPU for BODY, which has UNITS units of work, or
   as many as its argument before the units says if this is 0.  */
void
wrap_for_gpu (llvm::Function &body, const std::string &name, int64_t units)
{
    llvm::LLVMContext &c = body.getContext ();
    llvm::Type *i64 = llvm::Type::getInt64Ty (c);
    unsigned count = unsigned (body.arg_size ());

    SmallVector<llvm::Type *> types;

    for (unsigned i = 0; i < count - 2; i++)
    {
        llvm::Type *t = body.getArg (i)->getType ();

        types.push_back (t->isPointerTy () ? llvm::PointerType::get (c, 1) : t);
    }

    auto *ty
        = llvm::FunctionType::get (llvm::Type::getVoidTy (c), types, false);

    auto *func = llvm::Function::Create (ty, llvm::Function::ExternalLinkage,
                                         name, body.getParent ());

    func->setCallingConv (llvm::CallingConv::AMDGPU_KERNEL);
    func->setVisibility (llvm::GlobalValue::ProtectedVisibility);
    func->addFnAttr ("amdgpu-flat-work-group-size",
                     "1," + std::to_string (yo_groupsize));

    auto *start = llvm::BasicBlock::Create (c, "", func);
    auto *work = llvm::BasicBlock::Create (c, "", func);
    auto *end = llvm::BasicBlock::Create (c, "", func);

    llvm::IRBuilder<> b (start);

    /* The items of a wave run in step and have consecutive numbers.  So the
       unit is written as a number that all of them share, and one of the
       lane.  LLVM can then do everything once for the wave that does not
       depend on the lane.  */
    llvm::Value *group
        = b.CreateIntrinsic (llvm::Intrinsic::amdgcn_workgroup_id_x, {});

    llvm::Value *item
        = b.CreateIntrinsic (llvm::Intrinsic::amdgcn_workitem_id_x, {});

    llvm::Value *lane_mask = b.CreateSub (
        b.CreateIntrinsic (llvm::Intrinsic::amdgcn_wavefrontsize, {}),
        b.getInt32 (1));

    llvm::Value *lane = b.CreateAnd (item, lane_mask);
    llvm::Value *wave = b.CreateIntrinsic (
        llvm::Intrinsic::amdgcn_readfirstlane, { b.getInt32Ty () },
        { b.CreateAnd (item, b.CreateNot (lane_mask)) });

    llvm::Value *first = b.CreateNUWAdd (
        b.CreateNUWMul (b.CreateZExt (group, i64), b.getInt64 (yo_groupsize)),
        b.CreateZExt (wave, i64));

    llvm::Value *unit = b.CreateDisjointOr (first, b.CreateZExt (lane, i64));

    llvm::Value *last
        = units ? static_cast<llvm::Value *> (b.getInt64 (uint64_t (units)))
                : func->getArg (count - 3);

    b.CreateCondBr (b.CreateICmpULT (unit, last), work, end);

    b.SetInsertPoint (work);
    SmallVector<llvm::Value *> args;

    for (unsigned i = 0; i < count - 2; i++)
    {
        llvm::Type *t = body.getArg (i)->getType ();
        llvm::Argument *arg = func->getArg (i);

        args.push_back (t->isPointerTy () ? b.CreateAddrSpaceCast (arg, t)
                                          : arg);

        for (const llvm::Attribute &x : body.getAttributes ().getParamAttrs (i))
            func->addParamAttr (i, x);
    }

    args.push_back (unit);
    args.push_back (b.CreateNUWAdd (unit, b.getInt64 (1)));
    b.CreateCall (&body, args);
    b.CreateBr (end);

    b.SetInsertPoint (end);
    b.CreateRetVoid ();
    body.addFnAttr (llvm::Attribute::AlwaysInline);
}

}
