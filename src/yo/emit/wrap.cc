/* wrap.cc - Functions that the device calls.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   - On processors, it is a function of the type yo_step_t.
   - On GPUs, it is a kernel with the slots and numbers as arguments, and the
     number of the work item is the unit.  */

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "pass/pass.h"

using llvm::SmallVector;

namespace yo
{

namespace
{

/* Add the function NAME with arguments of the types PARAMS to the module of
   BODY.  Return it without any code.  */
llvm::Function *
add_function (llvm::Function &body, const std::string &name,
              llvm::ArrayRef<llvm::Type *> params)
{
    auto *none = llvm::Type::getVoidTy (body.getContext ());

    return llvm::Function::Create (
        llvm::FunctionType::get (none, params, false),
        llvm::Function::ExternalLinkage, name, body.getParent ());
}

}

/* Add the function NAME of the type yo_step_t, which calls BODY.  */
void
wrap_for_cpu (llvm::Function &body, const std::string &name)
{
    llvm::LLVMContext &c = body.getContext ();
    llvm::Type *ptr = llvm::PointerType::get (c, 0);
    llvm::Type *i64 = llvm::Type::getInt64Ty (c);
    llvm::Function *func = add_function (body, name, { ptr, ptr, i64, i64 });

    llvm::IRBuilder<> b (llvm::BasicBlock::Create (c, "", func));
    SmallVector<llvm::Value *> args;
    unsigned slots = 0, numbers = 0;

    for (llvm::Argument &arg : llvm::drop_end (body.args (), 2))
    {
        llvm::Type *t = arg.getType ();
        bool isslot = t->isPointerTy ();
        llvm::Value *from = b.CreateConstInBoundsGEP1_64 (
            t, func->getArg (isslot ? 0 : 1), isslot ? slots++ : numbers++);

        args.push_back (b.CreateLoad (t, from));
    }

    args.append ({ func->getArg (2), func->getArg (3) });

    b.CreateCall (&body, args);
    b.CreateRetVoid ();

    /* What is known about the pointers is only written at the body.  */
    body.addFnAttr (llvm::Attribute::NoInline);
}

/* Return the number of the work item that runs B on a GPU of AMD.  The items of
   a wave run in step and have consecutive numbers.  So this is written as a
   number that all of them share, and one of the lane.  LLVM can then do
   everything once for the wave that does not depend on the lane.  */
static llvm::Value *
get_unit_of_amd (llvm::IRBuilder<> &b)
{
    llvm::Type *i64 = b.getInt64Ty ();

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

    return b.CreateDisjointOr (first, b.CreateZExt (lane, i64));
}

/* Return the number of the thread that runs B on a GPU of NVIDIA.  */
static llvm::Value *
get_unit_of_nvidia (llvm::IRBuilder<> &b)
{
    llvm::Type *i64 = b.getInt64Ty ();
    llvm::Value *group
        = b.CreateIntrinsic (llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x, {});

    llvm::Value *item
        = b.CreateIntrinsic (llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x, {});

    return b.CreateDisjointOr (
        b.CreateNUWMul (b.CreateZExt (group, i64), b.getInt64 (yo_groupsize)),
        b.CreateZExt (item, i64));
}

/* Add the kernel NAME for TARGET, whose items call BODY for one unit each.
   There are UNITS of them, or as many as the argument before the units says if
   this is 0.  */
void
wrap_for_gpu (llvm::Function &body, const yo_target_t &target,
              const std::string &name, int64_t units)
{
    llvm::LLVMContext &c = body.getContext ();
    SmallVector<llvm::Type *> types;

    for (llvm::Argument &arg : llvm::drop_end (body.args (), 2))
        types.push_back (arg.getType ()->isPointerTy ()
                             ? llvm::PointerType::get (c, 1)
                             : arg.getType ());

    llvm::Function *func = add_function (body, name, types);

    if (is_nvidia (target))
    {
        func->setCallingConv (llvm::CallingConv::PTX_Kernel);
    }
    else
    {
        func->setCallingConv (llvm::CallingConv::AMDGPU_KERNEL);
        func->setVisibility (llvm::GlobalValue::ProtectedVisibility);
        func->addFnAttr ("amdgpu-flat-work-group-size",
                         "1," + std::to_string (yo_groupsize));
    }

    auto *start = llvm::BasicBlock::Create (c, "", func);
    auto *work = llvm::BasicBlock::Create (c, "", func);
    auto *end = llvm::BasicBlock::Create (c, "", func);

    llvm::IRBuilder<> b (start);
    llvm::Value *unit
        = is_nvidia (target) ? get_unit_of_nvidia (b) : get_unit_of_amd (b);
    llvm::Value *count = b.getInt64 (units);

    if (!units)
        count = func->getArg (func->arg_size () - 1);

    b.CreateCondBr (b.CreateICmpULT (unit, count), work, end);
    b.SetInsertPoint (work);

    SmallVector<llvm::Value *> args;

    for (llvm::Argument &arg : func->args ())
    {
        unsigned i = arg.getArgNo ();
        llvm::Type *t = body.getArg (i)->getType ();

        args.push_back (t->isPointerTy () ? b.CreateAddrSpaceCast (&arg, t)
                                          : &arg);

        for (const llvm::Attribute &x : body.getAttributes ().getParamAttrs (i))
            func->addParamAttr (i, x);
    }

    args.append ({ unit, b.CreateNUWAdd (unit, b.getInt64 (1)) });

    b.CreateCall (&body, args);
    b.CreateBr (end);

    b.SetInsertPoint (end);
    b.CreateRetVoid ();
    body.addFnAttr (llvm::Attribute::AlwaysInline);
}

}
