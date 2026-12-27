/* The functions that a device calls to run a step.
   SPDX-License-Identifier: MIT

     - On processors, it is a function of C: void step (void *const *slots,
       const int64_t *numbers, int64_t first, int64_t last).
     - On GPUs, it is a kernel with the slots and numbers as arguments, and the
       number of the work item is the unit.  */

#include "gen.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"

using llvm::SmallVector;

namespace yo {

/* The most work items in a group.  */
static constexpr unsigned groupsize = 256;

/* Create the function that a processor calls for BODY.  */
void wrapcpu(llvm::Function &body, const std::string &name)
{
    llvm::LLVMContext &c = body.getContext();
    llvm::Type *ptr = llvm::PointerType::get(c, 0);
    llvm::Type *i64 = llvm::Type::getInt64Ty(c);
    auto *type = llvm::FunctionType::get(llvm::Type::getVoidTy(c),
                                         {ptr, ptr, i64, i64}, false);
    auto *func = llvm::Function::Create(
        type, llvm::Function::ExternalLinkage, name, body.getParent());
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(c, "", func));

    SmallVector<llvm::Value *> args;
    unsigned slots = 0, numbers = 0;
    unsigned count = unsigned(body.arg_size());

    for (unsigned i = 0; i < count - 2; i++) {
        llvm::Type *t = body.getArg(i)->getType();
        bool isslot = t->isPointerTy();
        llvm::Value *from = b.CreateConstInBoundsGEP1_64(
            t, func->getArg(isslot ? 0 : 1), isslot ? slots++ : numbers++);
        args.push_back(b.CreateLoad(t, from));
    }
    args.push_back(func->getArg(2));
    args.push_back(func->getArg(3));

    b.CreateCall(&body, args);
    b.CreateRetVoid();

    /* What is known about the pointers is only written at the body.  */
    body.addFnAttr(llvm::Attribute::NoInline);
}

/* Create the kernel of a GPU for BODY, which has UNITS units of work.  */
void wrapgpu(llvm::Function &body, const std::string &name, int64_t units)
{
    llvm::LLVMContext &c = body.getContext();
    llvm::Type *i64 = llvm::Type::getInt64Ty(c);
    unsigned count = unsigned(body.arg_size());

    SmallVector<llvm::Type *> types;
    for (unsigned i = 0; i < count - 2; i++) {
        llvm::Type *t = body.getArg(i)->getType();
        types.push_back(t->isPointerTy() ? llvm::PointerType::get(c, 1) : t);
    }

    auto *type =
        llvm::FunctionType::get(llvm::Type::getVoidTy(c), types, false);
    auto *func = llvm::Function::Create(
        type, llvm::Function::ExternalLinkage, name, body.getParent());
    func->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
    func->setVisibility(llvm::GlobalValue::ProtectedVisibility);
    func->addFnAttr("amdgpu-flat-work-group-size",
                    "1," + std::to_string(groupsize));

    auto *start = llvm::BasicBlock::Create(c, "", func);
    auto *work = llvm::BasicBlock::Create(c, "", func);
    auto *end = llvm::BasicBlock::Create(c, "", func);
    llvm::IRBuilder<> b(start);

    llvm::Value *group =
        b.CreateIntrinsic(llvm::Intrinsic::amdgcn_workgroup_id_x, {});
    llvm::Value *item =
        b.CreateIntrinsic(llvm::Intrinsic::amdgcn_workitem_id_x, {});
    llvm::Value *unit = b.CreateNUWAdd(
        b.CreateNUWMul(b.CreateZExt(group, i64), b.getInt64(groupsize)),
        b.CreateZExt(item, i64));
    b.CreateCondBr(b.CreateICmpULT(unit, b.getInt64(uint64_t(units))), work,
                   end);

    b.SetInsertPoint(work);
    SmallVector<llvm::Value *> args;
    for (unsigned i = 0; i < count - 2; i++) {
        llvm::Type *t = body.getArg(i)->getType();
        llvm::Argument *arg = func->getArg(i);
        args.push_back(t->isPointerTy() ? b.CreateAddrSpaceCast(arg, t) : arg);

        for (const llvm::Attribute &x : body.getAttributes().getParamAttrs(i))
            func->addParamAttr(i, x);
    }
    args.push_back(unit);
    args.push_back(b.CreateNUWAdd(unit, b.getInt64(1)));
    b.CreateCall(&body, args);
    b.CreateBr(end);

    b.SetInsertPoint(end);
    b.CreateRetVoid();
    body.addFnAttr(llvm::Attribute::AlwaysInline);
}

} // namespace yo
