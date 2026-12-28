//===- FarStores.cpp - Stores past the caches -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "yo/Pipeline.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace mlir;
using namespace yo;

namespace {

bool isPrefetch(const llvm::Instruction &X) {
  auto *Call = dyn_cast<llvm::IntrinsicInst>(&X);
  return Call && Call->getIntrinsicID() == llvm::Intrinsic::prefetch;
}

/// The results of a step are its last pointer.
llvm::Argument *getResults(llvm::Function &Body) {
  llvm::Argument *Out = nullptr;
  for (llvm::Argument &Arg : Body.args()) {
    if (Arg.getType()->isPointerTy())
      Out = &Arg;
  }
  return Out;
}

/// Return whether \p Body reads its results, or may do so.
bool readsResults(llvm::Function &Body) {
  llvm::Argument *Out = getResults(Body);
  return llvm::any_of(llvm::instructions(Body), [&](llvm::Instruction &X) {
    if (!X.mayReadFromMemory() || isPrefetch(X))
      return false;
    const llvm::Value *From = llvm::getLoadStorePointerOperand(&X);
    return !From || llvm::getUnderlyingObject(From) == Out;
  });
}

/// Results of so many bytes are too large for the caches, together with all
/// that a step reads. Without them, the processor would read the old contents
/// of each line first.
uint64_t getFarBytes(const TargetInfo &Target) { return Target.L3Bytes / 2; }
uint64_t getAllFarBytes(const TargetInfo &Target) { return 2 * Target.L3Bytes; }

/// Return whether the known lengths of \p Body are too large for the caches.
bool isFar(llvm::Function &Body, const TargetInfo &Target) {
  uint64_t All = 0;
  for (llvm::Argument &Arg : Body.args()) {
    if (Arg.getType()->isPointerTy())
      All += Arg.getDereferenceableBytes();
  }
  llvm::Argument *Out = getResults(Body);
  return Target.L3Bytes && Out && All >= getAllFarBytes(Target) &&
         Out->getDereferenceableBytes() >= getFarBytes(Target);
}

/// Write the results of \p Body past the caches. This only pays if nothing in
/// the step reads them.
void changeStores(llvm::Function &Body) {
  llvm::Argument *Out = getResults(Body);
  if (readsResults(Body))
    return;

  SmallVector<llvm::StoreInst *> Stores;
  for (llvm::Instruction &X : llvm::instructions(Body)) {
    auto *Store = dyn_cast<llvm::StoreInst>(&X);
    if (!Store || llvm::getUnderlyingObject(Store->getPointerOperand()) != Out)
      continue;
    auto *Ty =
        dyn_cast<llvm::FixedVectorType>(Store->getValueOperand()->getType());
    uint64_t Size = Ty ? Ty->getPrimitiveSizeInBits() / 8 : 0;
    if (Store->isSimple() && Size >= 16 && Store->getAlign() >= Size)
      Stores.push_back(Store);
  }
  if (Stores.empty())
    return;

  llvm::LLVMContext &C = Body.getContext();
  llvm::IRBuilder<> B(C);
  auto *Mark =
      llvm::MDNode::get(C, llvm::ConstantAsMetadata::get(B.getInt32(1)));
  for (llvm::StoreInst *Store : Stores)
    Store->setMetadata(llvm::LLVMContext::MD_nontemporal, Mark);
  // Other threads must see these before the end of the step.
  for (llvm::BasicBlock &Block : Body) {
    if (isa<llvm::ReturnInst>(Block.getTerminator())) {
      B.SetInsertPoint(Block.getTerminator());
      B.CreateIntrinsic(llvm::Intrinsic::x86_sse_sfence, {});
    }
  }
}

/// The lengths of a tensor that a step has as an argument: numbers, or ~I for
/// argument I.
using ArgumentShape = std::pair<unsigned, SmallVector<int64_t>>;

/// Return the dynamic shapes among the arguments of \p Func.
SmallVector<ArgumentShape> findShapes(LLVM::LLVMFuncOp Func) {
  SmallVector<ArgumentShape> Shapes;
  for (unsigned I = 0; I < Func.getNumArguments(); ++I) {
    if (auto Shape = Func.getArgAttrOfType<DenseI64ArrayAttr>(I, mark::Shape))
      Shapes.push_back({I, llvm::to_vector(Shape.asArrayRef())});
  }
  return Shapes;
}

} // namespace

void yo::addFarCopy(llvm::Function &Body, Operation *Func,
                    const TargetInfo &Target) {
  llvm::Argument *Out = getResults(Body);
  if (!Target.L3Bytes || !Out || readsResults(Body))
    return;
  SmallVector<ArgumentShape> Shapes = findShapes(cast<LLVM::LLVMFuncOp>(Func));
  const auto *Results = llvm::find_if(Shapes, [&](const ArgumentShape &X) {
    return X.first == Out->getArgNo();
  });
  if (Results == Shapes.end())
    return;

  // Without known lengths, what can be accessed is one element.
  constexpr uint64_t Line = 64;
  uint64_t Element = Out->getDereferenceableBytes();
  int64_t Row = Results->second.back();
  if (!Element || Line % Element ||
      (Row >= 0 && uint64_t(Row) * Element % Line))
    return;

  auto *Call = cast<llvm::CallInst>(*Body.user_begin());
  llvm::IRBuilder<> B(Call);
  llvm::Value *All = B.getInt64(0), *Bytes = nullptr;
  for (llvm::Argument &Arg : Body.args()) {
    if (!Arg.getType()->isPointerTy())
      continue;
    llvm::Value *Size = B.getInt64(Arg.getDereferenceableBytes());
    for (const ArgumentShape &X : Shapes) {
      if (X.first != Arg.getArgNo())
        continue;
      for (int64_t N : X.second)
        Size = B.CreateMul(Size, N < 0 ? Call->getArgOperand(unsigned(~N))
                                       : B.getInt64(uint64_t(N)));
    }
    All = B.CreateAdd(All, Size);
    if (&Arg == Out)
      Bytes = Size;
  }
  llvm::Value *IsLarge =
      B.CreateAnd(B.CreateICmpUGE(All, B.getInt64(getAllFarBytes(Target))),
                  B.CreateICmpUGE(Bytes, B.getInt64(getFarBytes(Target))));

  llvm::ValueToValueMapTy Map;
  llvm::Function *Far = llvm::CloneFunction(&Body, Map);
  Far->setName(Body.getName() + ".far");
  if (Row < 0) {
    uint64_t Rest = Line / Element - 1;
    llvm::Value *Length = Call->getArgOperand(unsigned(~Row));
    IsLarge = B.CreateAnd(IsLarge, B.CreateIsNull(B.CreateAnd(Length, Rest)));
    llvm::Argument *Arg = Far->getArg(unsigned(~Row));
    llvm::IRBuilder<> Start(&*Far->getEntryBlock().getFirstInsertionPt());
    llvm::Value *Whole = Start.CreateAnd(Arg, ~Rest);
    Arg->replaceUsesWithIf(Whole,
                           [&](llvm::Use &X) { return X.getUser() != Whole; });
  }

  llvm::Instruction *Then = nullptr, *Else = nullptr;
  llvm::SplitBlockAndInsertIfThenElse(IsLarge, Call, &Then, &Else);
  auto *Other = cast<llvm::CallInst>(Call->clone());
  Other->setCalledFunction(Far);
  Other->insertBefore(Then->getIterator());
  Call->moveBefore(Else->getIterator());
}

void yo::writePastCaches(llvm::Module &Mod, const TargetInfo &Target) {
  for (llvm::Function &F : Mod) {
    if (F.getName().ends_with(".body.far") ||
        (F.getName().ends_with(".body") && isFar(F, Target)))
      changeStores(F);
  }
}
