/* wrap.cc - Functions that the device calls.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   - On processors, it is a function of the type yo_step_t.
   - On GPUs, it is a kernel with the slots and numbers as arguments, and the
     number of the work item is the unit.  */

#include "llvm/ADT/SmallBitVector.h"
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

/* Let TARGET, a GPU, launch FUNC.  */
static void
make_kernel (llvm::Function &func, const yo_target_t &target)
{
    if (is_nvidia (target))
    {
        func.setCallingConv (llvm::CallingConv::PTX_Kernel);

        return;
    }

    func.setCallingConv (llvm::CallingConv::AMDGPU_KERNEL);
    func.setVisibility (llvm::GlobalValue::ProtectedVisibility);
    func.addFnAttr ("amdgpu-flat-work-group-size",
                    "1," + std::to_string (yo_groupsize));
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

    make_kernel (*func, target);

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

/* Let the items of the group that runs B wait for each other, and see what the
   others wrote.  */
static void
wait_for_others (llvm::IRBuilder<> &b, const yo_target_t &target)
{
    if (is_nvidia (target))
    {
        b.CreateIntrinsic (llvm::Intrinsic::nvvm_barrier_cta_sync_aligned_all,
                           {}, { b.getInt32 (0) });

        return;
    }

    auto scope = b.getContext ().getOrInsertSyncScopeID ("workgroup");

    b.CreateFence (llvm::AtomicOrdering::Release, scope);
    b.CreateIntrinsic (llvm::Intrinsic::amdgcn_s_barrier, {});
    b.CreateFence (llvm::AtomicOrdering::Acquire, scope);
}

/* Add code to B that runs PHASE with the arguments ARGS for all units of the
   row that belong to an item, whose number in all groups is UNIT.  */
static void
run_phase (llvm::IRBuilder<> &b, const row_phase_t &phase,
           llvm::ArrayRef<llvm::Value *> args, llvm::Value *unit)
{
    llvm::LLVMContext &c = b.getContext ();
    llvm::Function *func = b.GetInsertBlock ()->getParent ();
    llvm::BasicBlock *before = b.GetInsertBlock ();
    auto *work = llvm::BasicBlock::Create (c, "", func);
    auto *end = llvm::BasicBlock::Create (c, "", func);
    SmallVector<llvm::Value *> own;

    for (uint32_t i : phase.args)
    {
        llvm::Type *t = phase.body->getArg (own.size ())->getType ();

        own.push_back (b.CreateAddrSpaceCast (args[i], t));
    }

    llvm::Value *row = b.CreateUDiv (unit, b.getInt64 (yo_groupsize));
    llvm::Value *item = b.CreateURem (unit, b.getInt64 (yo_groupsize));
    llvm::Value *first = b.CreateNUWMul (row, b.getInt64 (phase.units));
    llvm::Value *count = b.getInt64 (phase.units);

    b.CreateCondBr (b.CreateICmpULT (item, count), work, end);
    b.SetInsertPoint (work);

    llvm::PHINode *at = b.CreatePHI (b.getInt64Ty (), 2);
    llvm::Value *now = b.CreateNUWAdd (first, at);
    llvm::Value *next = b.CreateNUWAdd (at, b.getInt64 (yo_groupsize));

    own.append ({ now, b.CreateNUWAdd (now, b.getInt64 (1)) });
    b.CreateCall (phase.body, own);
    at->addIncoming (item, before);
    at->addIncoming (next, work);

    b.CreateCondBr (b.CreateICmpULT (next, count), work, end);
    b.SetInsertPoint (end);
}

void
join_for_gpu (llvm::ArrayRef<row_phase_t> phases, const yo_target_t &target,
              const std::string &name)
{
    llvm::Function &body = *phases[0].body;
    llvm::LLVMContext &c = body.getContext ();
    size_t count = 0;

    for (const row_phase_t &phase : phases)
        for (uint32_t i : phase.args)
            count = std::max<size_t> (count, i + 1);

    SmallVector<llvm::Type *> types (count, llvm::PointerType::get (c, 1));
    llvm::Function *func = add_function (body, name, types);
    llvm::SmallBitVector is_written (count);

    make_kernel (*func, target);

    for (const row_phase_t &phase : phases)
    {
        is_written.set (phase.args.back ());

        for (auto [i, arg] : llvm::enumerate (phase.args))
            for (auto kind :
                 { llvm::Attribute::Alignment, llvm::Attribute::Dereferenceable,
                   llvm::Attribute::NonNull, llvm::Attribute::NoUndef })
                if (!func->hasParamAttribute (arg, kind)
                    && phase.body->hasParamAttribute (i, kind))
                    func->addParamAttr (
                        arg, phase.body->getParamAttribute (i, kind));

        phase.body->addFnAttr (llvm::Attribute::AlwaysInline);
    }

    /* LLVM thinks that nobody else changes such memory, not even while an item
       waits for others.  */
    for (llvm::Argument &arg : func->args ())
        if (!is_written[arg.getArgNo ()])
            arg.addAttr (llvm::Attribute::NoAlias);

    llvm::IRBuilder<> b (llvm::BasicBlock::Create (c, "", func));
    llvm::Value *unit
        = is_nvidia (target) ? get_unit_of_nvidia (b) : get_unit_of_amd (b);

    SmallVector<llvm::Value *> args (llvm::make_pointer_range (func->args ()));

    for (const row_phase_t &phase : phases)
    {
        if (&phase != phases.begin ())
            wait_for_others (b, target);

        run_phase (b, phase, args, unit);
    }

    b.CreateRetVoid ();
}

}
