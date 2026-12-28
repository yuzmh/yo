//===- WrapSteps.cpp - Functions that the device calls --------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
//   - On processors, it is a function of C: void step (void *const *slots,
//     const int64_t *numbers, int64_t first, int64_t last).
//   - On GPUs, it is a kernel with the slots and numbers as arguments, and the
//     number of the work item is the unit.
//
//===----------------------------------------------------------------------===//

#include "yo/Pipeline.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"

using llvm::SmallVector;

namespace yo {

/// Create the function that a processor calls for \p Body.
void wrapForCPU(llvm::Function &Body, const std::string &Name) {
  llvm::LLVMContext &C = Body.getContext();
  llvm::Type *Ptr = llvm::PointerType::get(C, 0);
  llvm::Type *I64 = llvm::Type::getInt64Ty(C);
  auto *Ty = llvm::FunctionType::get(llvm::Type::getVoidTy(C),
                                     {Ptr, Ptr, I64, I64}, false);
  auto *Func = llvm::Function::Create(Ty, llvm::Function::ExternalLinkage, Name,
                                      Body.getParent());
  llvm::IRBuilder<> B(llvm::BasicBlock::Create(C, "", Func));

  SmallVector<llvm::Value *> Args;
  unsigned Slots = 0, Numbers = 0;
  unsigned Count = unsigned(Body.arg_size());

  for (unsigned I = 0; I < Count - 2; I++) {
    llvm::Type *T = Body.getArg(I)->getType();
    bool IsSlot = T->isPointerTy();
    llvm::Value *From = B.CreateConstInBoundsGEP1_64(
        T, Func->getArg(IsSlot ? 0 : 1), IsSlot ? Slots++ : Numbers++);
    Args.push_back(B.CreateLoad(T, From));
  }
  Args.push_back(Func->getArg(2));
  Args.push_back(Func->getArg(3));

  B.CreateCall(&Body, Args);
  B.CreateRetVoid();

  // What is known about the pointers is only written at the body.
  Body.addFnAttr(llvm::Attribute::NoInline);
}

/// Create the kernel of a GPU for \p Body, which has \p Units units of work, or
/// as many as its argument before the units says if this is 0.
void wrapForGPU(llvm::Function &Body, const std::string &Name, int64_t Units) {
  llvm::LLVMContext &C = Body.getContext();
  llvm::Type *I64 = llvm::Type::getInt64Ty(C);
  unsigned Count = unsigned(Body.arg_size());

  SmallVector<llvm::Type *> Types;
  for (unsigned I = 0; I < Count - 2; I++) {
    llvm::Type *T = Body.getArg(I)->getType();
    Types.push_back(T->isPointerTy() ? llvm::PointerType::get(C, 1) : T);
  }

  auto *Ty = llvm::FunctionType::get(llvm::Type::getVoidTy(C), Types, false);
  auto *Func = llvm::Function::Create(Ty, llvm::Function::ExternalLinkage, Name,
                                      Body.getParent());
  Func->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
  Func->setVisibility(llvm::GlobalValue::ProtectedVisibility);
  Func->addFnAttr("amdgpu-flat-work-group-size",
                  "1," + std::to_string(GroupSize));

  auto *Start = llvm::BasicBlock::Create(C, "", Func);
  auto *Work = llvm::BasicBlock::Create(C, "", Func);
  auto *End = llvm::BasicBlock::Create(C, "", Func);
  llvm::IRBuilder<> B(Start);

  // The items of a wave run in step and have consecutive numbers. So the unit
  // is written as a number that all of them share, and one of the lane. LLVM
  // can then do everything once for the wave that does not depend on the lane.
  llvm::Value *Group =
      B.CreateIntrinsic(llvm::Intrinsic::amdgcn_workgroup_id_x, {});
  llvm::Value *Item =
      B.CreateIntrinsic(llvm::Intrinsic::amdgcn_workitem_id_x, {});
  llvm::Value *LaneMask =
      B.CreateSub(B.CreateIntrinsic(llvm::Intrinsic::amdgcn_wavefrontsize, {}),
                  B.getInt32(1));
  llvm::Value *Lane = B.CreateAnd(Item, LaneMask);
  llvm::Value *Wave =
      B.CreateIntrinsic(llvm::Intrinsic::amdgcn_readfirstlane, {B.getInt32Ty()},
                        {B.CreateAnd(Item, B.CreateNot(LaneMask))});
  llvm::Value *First = B.CreateNUWAdd(
      B.CreateNUWMul(B.CreateZExt(Group, I64), B.getInt64(GroupSize)),
      B.CreateZExt(Wave, I64));
  llvm::Value *Unit = B.CreateDisjointOr(First, B.CreateZExt(Lane, I64));
  llvm::Value *Last =
      Units ? static_cast<llvm::Value *>(B.getInt64(uint64_t(Units)))
            : Func->getArg(Count - 3);
  B.CreateCondBr(B.CreateICmpULT(Unit, Last), Work, End);

  B.SetInsertPoint(Work);
  SmallVector<llvm::Value *> Args;
  for (unsigned I = 0; I < Count - 2; I++) {
    llvm::Type *T = Body.getArg(I)->getType();
    llvm::Argument *Arg = Func->getArg(I);
    Args.push_back(T->isPointerTy() ? B.CreateAddrSpaceCast(Arg, T) : Arg);

    for (const llvm::Attribute &X : Body.getAttributes().getParamAttrs(I))
      Func->addParamAttr(I, X);
  }
  Args.push_back(Unit);
  Args.push_back(B.CreateNUWAdd(Unit, B.getInt64(1)));
  B.CreateCall(&Body, Args);
  B.CreateBr(End);

  B.SetInsertPoint(End);
  B.CreateRetVoid();
  Body.addFnAttr(llvm::Attribute::AlwaysInline);
}

} // namespace yo
