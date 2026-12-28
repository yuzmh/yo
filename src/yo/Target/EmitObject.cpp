//===- EmitObject.cpp - From steps to machine code ------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Each step has a body, and a function around it that the device calls.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/ArithCommon/AttrToLLVMConverter.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "yo/Context.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Runtime/ThreadPool.h"
#include "yo/Support/Error.h"
#include "yo/Support/Host.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace mlir;

namespace yo {

namespace {

/// Tell LLVM what is known about the pointers of \p Func.
void addHints(func::FuncOp Func) {
  MLIRContext *C = Func.getContext();
  Builder B(C);
  unsigned Count = Func.getNumArguments();
  unsigned Out = 0;

  for (BlockArgument Arg : Func.getArguments()) {
    if (isa<MemRefType>(Arg.getType()))
      Out = Arg.getArgNumber();
  }

  for (unsigned I = 0; I < Count; I++) {
    Func.setArgAttr(I, "llvm.noundef", B.getUnitAttr());

    auto Ty = dyn_cast<MemRefType>(Func.getArgument(I).getType());
    if (!Ty)
      continue;

    int64_t Bytes = Ty.getNumElements() * Ty.getElementTypeBitWidth();
    Func.setArgAttr(I, "llvm.noalias", B.getUnitAttr());
    Func.setArgAttr(I, "llvm.nonnull", B.getUnitAttr());
    Func.setArgAttr(I, "llvm.align", B.getI64IntegerAttr(64));
    Func.setArgAttr(I, "llvm.dereferenceable", B.getI64IntegerAttr(Bytes / 8));
    if (I != Out)
      Func.setArgAttr(I, "llvm.readonly", B.getUnitAttr());
  }
}

/// Replace \p Op on a long double by a call of the C library, whose name is the
/// one of the operation with an L.
void callLongDouble(ModuleOp Mod, Operation *Op) {
  std::string Name = (Op->getName().stripDialect() + "l").str();
  OpBuilder B = OpBuilder::atBlockEnd(Mod.getBody());

  if (!Mod.lookupSymbol(Name))
    func::FuncOp::create(
        B, Op->getLoc(), Name,
        B.getFunctionType(Op->getOperandTypes(), Op->getResultTypes()))
        .setPrivate();

  B.setInsertionPoint(Op);
  Op->replaceAllUsesWith(func::CallOp::create(
      B, Op->getLoc(), Name, Op->getResultTypes(), Op->getOperands()));
  Op->erase();
}

/// Let the C library compute functions that MLIR would only build from others,
/// which loses all digits for small numbers.
LogicalResult useLibrary(ModuleOp Mod) {
  SmallVector<Operation *> All;
  Mod.walk([&](Operation *Op) {
    bool Exact = isa<math::ExpM1Op, math::Log1pOp>(Op);

    if (Op->getNumResults() == 1 && Op->getResult(0).getType().isF80() &&
        (Exact || isa<math::CbrtOp, math::AsinhOp, math::AcoshOp, math::AtanhOp,
                      math::ErfOp, math::ErfcOp>(Op)))
      callLongDouble(Mod, Op);
    else if (Exact)
      All.push_back(Op);
  });

  RewritePatternSet Set(Mod.getContext());
  populateMathToLibmConversionPatterns(Set);

  return applyOpPatternsGreedily(All, std::move(Set));
}

/// The stack of a work item is in an address space of its own, and memory of a
/// group is a global.
void moveStack(ModuleOp Mod) {
  constexpr int Space = 5;
  unsigned NumGlobals = 0;
  SmallVector<memref::AllocaOp> All;
  Mod.walk([&](memref::AllocaOp Op) { All.push_back(Op); });

  for (memref::AllocaOp Op : All) {
    OpBuilder B(Op);
    MemRefType Ty = Op.getType();
    if (Ty.getMemorySpaceAsInt() == GroupSpace) {
      std::string Name = "group" + std::to_string(NumGlobals++);
      auto Top =
          OpBuilder::atBlockBegin(Op->getParentOfType<ModuleOp>().getBody());
      memref::GlobalOp::create(Top, Op.getLoc(), Name,
                               B.getStringAttr("private"), Ty, B.getUnitAttr(),
                               /*constant=*/false, /*alignment=*/IntegerAttr());
      Op.replaceAllUsesWith(
          memref::GetGlobalOp::create(B, Op.getLoc(), Ty, Name).getResult());
      Op.erase();
      continue;
    }
    auto Own = MemRefType::get(Ty.getShape(), Ty.getElementType(),
                               Ty.getLayout(), B.getI64IntegerAttr(Space));
    Value Memory =
        memref::AllocaOp::create(B, Op.getLoc(), Own, Op.getAlignmentAttr());
    Op.replaceAllUsesWith(
        memref::MemorySpaceCastOp::create(B, Op.getLoc(), Ty, Memory)
            .getResult());
    Op.erase();
  }
}

/// Let LLVM see the larger and the smaller of two numbers as one operation. It
/// only makes vectors of reductions that it knows.
void keepExtremes(ModuleOp Mod) {
  Mod.walk([](Operation *Op) {
    Type Ty = Op->getNumResults() ? Op->getResult(0).getType() : Type();
    if (!isa<arith::MaximumFOp, arith::MinimumFOp>(Op) ||
        !(getElementTypeOrSelf(Ty).isF32() || getElementTypeOrSelf(Ty).isF64()))
      return;
    // Vectors with several dimensions are cut later.
    if (auto Vector = dyn_cast<VectorType>(Ty); Vector && Vector.getRank() != 1)
      return;
    OpBuilder B(Op);
    LLVM::FastmathFlags Flags = arith::convertArithFastMathFlagsToLLVM(
        cast<arith::ArithFastMathInterface>(Op)
            .getFastMathFlagsAttr()
            .getValue());
    Value X = Op->getOperand(0), Y = Op->getOperand(1), Out;
    if (isa<arith::MaximumFOp>(Op))
      Out = LLVM::MaximumOp::create(B, Op->getLoc(), Ty, X, Y, Flags);
    else
      Out = LLVM::MinimumOp::create(B, Op->getLoc(), Ty, X, Y, Flags);
    Op->getResult(0).replaceAllUsesWith(Out);
    Op->erase();
  });
}

/// Convert the modules in \p Mod to the dialect llvm.
LogicalResult lowerToLLVM(ModuleOp Mod, const TargetInfo &Target) {
  PassManager All(Mod.getContext());
  All.enableVerifier(isFlagSet("YO_VERIFY"));
  OpPassManager &PM = All.nest<ModuleOp>();

  if (Target.IsGPU)
    moveStack(Mod);
  else
    keepExtremes(Mod);

  // Some accelerators convert small floats.
  if (StringRef(Target.CPU).starts_with("gfx9")) {
    ArithToAMDGPUConversionPassOptions Small;
    ConvertAMDGPUToROCDLPassOptions Chip;
    Small.chipset = Chip.chipset = Target.CPU;
    PM.addPass(createArithToAMDGPUConversionPass(Small));
    PM.addPass(createConvertAMDGPUToROCDLPass(Chip));
  }

  arith::ArithExpandOpsPassOptions Expand;
  Expand.includeBf16 = true;
  PM.addPass(arith::createArithExpandOpsPass(Expand));

  ConvertFuncToLLVMPassOptions Options;
  Options.useBarePtrCallConv = true;

  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
  PM.addPass(affine::createAffineExpandIndexOpsPass());
  PM.addPass(createLowerAffinePass());
  PM.addPass(createConvertVectorToLLVMPass());
  PM.addPass(createSCFToControlFlowPass());
  PM.addPass(memref::createExpandStridedMetadataPass());
  PM.addPass(createLowerAffinePass());
  PM.addPass(createConvertMathToLLVMPass());
  if (!Target.IsGPU)
    PM.addPass(createConvertMathToLibmPass());

  // Conversions of atomic operations need those of the branches.
  ConvertToLLVMPassOptions Rest;
  Rest.filterDialects = {"arith", "cf", "memref", "ub"};
  PM.addPass(createConvertToLLVMPass(Rest));
  PM.addPass(createConvertFuncToLLVMPass(Options));
  PM.addPass(createReconcileUnrealizedCastsPass());

  return All.run(Mod);
}

/// Start the parts of LLVM for \p Target. Only one thread may do that.
void startLLVM(const TargetInfo &Target) {
  if (Target.IsGPU) {
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
  } else {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  }
}

/// Return a machine for \p Target, or null on errors.
std::unique_ptr<llvm::TargetMachine>
createTargetMachine(const TargetInfo &Target) {
  std::string Error;
  llvm::Triple Triple(Target.Triple);
  const auto *Found = llvm::TargetRegistry::lookupTarget(Triple, Error);
  if (!Found) {
    (void)reportError("%s", Error.c_str());
    return nullptr;
  }

  llvm::TargetOptions Options;
  Options.AllowFPOpFusion = llvm::FPOpFusion::Fast;

  std::unique_ptr<llvm::TargetMachine> Machine(Found->createTargetMachine(
      Triple, Target.CPU, Target.Features, Options, llvm::Reloc::PIC_,
      std::nullopt, llvm::CodeGenOptLevel::Aggressive));
  if (!Machine)
    (void)reportError("LLVM has no compiler for %s", Target.CPU.c_str());

  return Machine;
}

/// Give \p Loop the property \p Name, with \p Number if it needs one.
void setProperty(llvm::Loop &Loop, StringRef Name,
                 std::optional<unsigned> Number = std::nullopt) {
  llvm::LLVMContext &C = Loop.getHeader()->getContext();
  SmallVector<llvm::Metadata *, 2> Property = {llvm::MDString::get(C, Name)};
  if (Number)
    Property.push_back(llvm::ConstantAsMetadata::get(
        llvm::ConstantInt::get(llvm::Type::getInt32Ty(C), *Number)));
  llvm::Metadata *All[] = {nullptr, llvm::MDNode::get(C, Property)};
  auto *Id = llvm::MDNode::getDistinct(C, All);
  Id->replaceOperandWith(0, Id);
  Loop.setLoopID(Id);
}

/// Return whether \p Loop is short, adds floats and calls nothing.
bool isPlainSum(const llvm::Loop &Loop) {
  constexpr unsigned MostOps = 16;
  bool HasSum = false;
  unsigned Ops = 0;
  for (llvm::BasicBlock *Block : Loop.blocks()) {
    for (llvm::Instruction &X : *Block) {
      if (isa<llvm::CallInst>(X))
        return false;
      if (!isa<llvm::FPMathOperator>(X))
        continue;
      // Only reductions may change their order.
      HasSum |= X.getOpcode() == llvm::Instruction::FAdd && X.hasAllowReassoc();
      ++Ops;
    }
  }
  return HasSum && Ops <= MostOps;
}

/// Tell LLVM what it cannot know about the loops of \p Mod.
void adviseLoops(llvm::Module &Mod) {
  constexpr unsigned Sums = 8, LongSum = 256, Long = 32;
  llvm::TargetLibraryInfoImpl Library(Mod.getTargetTriple());

  for (llvm::Function &F : Mod) {
    if (F.isDeclaration())
      continue;
    llvm::DominatorTree Tree(F);
    llvm::LoopInfo Loops(Tree);
    llvm::AssumptionCache Cache(F);
    llvm::TargetLibraryInfo Info(Library, &F);
    llvm::ScalarEvolution Trips(F, Info, Cache, Tree, Loops);

    for (llvm::Loop *Loop : Loops.getLoopsInPreorder()) {
      unsigned Count = Trips.getSmallConstantTripCount(Loop);
      // An addition takes up to four cycles, and two begin in each, but LLVM
      // only makes four sums at once.
      if (Loop->isInnermost() && Count >= LongSum && isPlainSum(*Loop))
        setProperty(*Loop, "llvm.loop.interleave.count", Sums);

      // Copies of a loop around a long one only make the code longer. Those
      // with a dynamic length are distributed, and long.
      llvm::Loop *Outer = Loop->getParentLoop();
      if ((!Count || Count >= Long) && Outer)
        setProperty(*Outer, "llvm.loop.unroll.disable");
    }
  }
}

/// Optimize \p Mod for \p Target and its \p Machine.
void optimize(llvm::Module &Mod, llvm::TargetMachine &Machine,
              const TargetInfo &Target) {
  llvm::PipelineTuningOptions Tuning;
  Tuning.LoopVectorization = !Target.IsGPU;
  Tuning.SLPVectorization = true;
  Tuning.LoopInterleaving = true;

  llvm::PassBuilder TheBuilder(&Machine, Tuning);
  llvm::LoopAnalysisManager Loops;
  llvm::FunctionAnalysisManager Functions;
  llvm::CGSCCAnalysisManager Calls;
  llvm::ModuleAnalysisManager Modules;

  // Vectors of functions like exp are in the C library.
  if (Target.HasVectorMath) {
    llvm::TargetLibraryInfoImpl Library(Mod.getTargetTriple(),
                                        llvm::VectorLibrary::LIBMVEC);
    Functions.registerPass(
        [&] { return llvm::TargetLibraryAnalysis(Library); });
  }

  TheBuilder.registerModuleAnalyses(Modules);
  TheBuilder.registerCGSCCAnalyses(Calls);
  TheBuilder.registerFunctionAnalyses(Functions);
  TheBuilder.registerLoopAnalyses(Loops);
  TheBuilder.crossRegisterProxies(Loops, Functions, Calls, Modules);

  TheBuilder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3)
      .run(Mod, Modules);
}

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
void writePastCaches(llvm::Function &Body) {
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

/// Whether results of dynamic length are too large for the caches is only known
/// at the launch. So add a copy of \p Body that writes past them, and let its
/// caller choose. The rows have to begin with a cache line, which the copy
/// counts on.
void addFarCopy(llvm::Function &Body, ArrayRef<ArgumentShape> Shapes,
                const TargetInfo &Target) {
  llvm::Argument *Out = getResults(Body);
  if (!Target.L3Bytes || !Out || readsResults(Body))
    return;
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

/// Set the properties that all functions of \p Mod have.
void addAttributes(llvm::Module &Mod, const TargetInfo &Target) {
  for (llvm::Function &F : Mod) {
    if (F.isDeclaration())
      continue;
    F.addFnAttr("target-cpu", Target.CPU);
    F.addFnAttr("target-features", Target.Features);
    F.addFnAttr("denormal-fp-math", "ieee,ieee");
    F.addFnAttr(llvm::Attribute::NoUnwind);
    if (!Target.IsGPU)
      F.addFnAttr("prefer-vector-width", std::to_string(Target.VectorBits));

    // MLIR exchanges lanes with a line of assembler, which has no memory.
    for (llvm::Instruction &X : llvm::instructions(F)) {
      auto *Call = dyn_cast<llvm::CallInst>(&X);
      if (Call && Call->isInlineAsm())
        Call->setDoesNotAccessMemory();
    }
  }
}

/// Write \p Mod to \p Bytes as a file of the kind \p Ty.
LogicalResult write(llvm::Module &Mod, llvm::TargetMachine &Machine,
                    llvm::CodeGenFileType Ty,
                    llvm::SmallVectorImpl<char> &Bytes) {
  llvm::raw_svector_ostream Stream(Bytes);
  llvm::legacy::PassManager Passes;

  if (Machine.addPassesToEmitFile(Passes, Stream, nullptr, Ty))
    return reportError("LLVM cannot write an object file for this device");
  Passes.run(Mod);

  return success();
}

/// A step on its way from MLIR to an object file. No two of them share
/// anything of LLVM, so that threads can compile them at the same time.
struct StepCompiler {
  const TargetInfo &Target;
  const std::string &Name;
  std::vector<char> &Object;
  std::unique_ptr<llvm::TargetMachine> Machine;
  llvm::LLVMContext Context;
  std::unique_ptr<llvm::Module> Code;
  std::string Error;

  StepCompiler(const TargetInfo &Target, const std::string &Name,
               std::vector<char> &Object)
      : Target(Target), Name(Name), Object(Object) {}

  LogicalResult translate(ModuleOp Mod, int64_t Units);
  LogicalResult compile();
};

/// Translate \p Mod, which has the step in the dialect llvm.
LogicalResult StepCompiler::translate(ModuleOp Mod, int64_t Units) {
  Machine = createTargetMachine(Target);
  if (!Machine)
    return failure();
  Code = translateModuleToLLVMIR(Mod, Context);
  if (!Code)
    return reportError("internal: MLIR cannot translate a step to LLVM");
  Code->setTargetTriple(llvm::Triple(Target.Triple));
  Code->setDataLayout(Machine->createDataLayout());

  llvm::Function *Body = Code->getFunction(Name);
  Body->setName(Name + ".body");
  Body->setLinkage(llvm::Function::InternalLinkage);
  if (Target.IsGPU)
    wrapForGPU(*Body, Name, Units);
  else
    wrapForCPU(*Body, Name);
  addAttributes(*Code, Target);
  if (llvm::Triple(Target.Triple).isX86())
    addFarCopy(*Body, findShapes(Mod.lookupSymbol<LLVM::LLVMFuncOp>(Name)),
               Target);
  return success();
}

/// Optimize the step, and write its object file.
LogicalResult StepCompiler::compile() {
  if (!Target.IsGPU)
    adviseLoops(*Code);
  if (llvm::verifyModule(*Code, &llvm::errs()))
    return reportError("internal: a step is not valid for LLVM");

  optimize(*Code, *Machine, Target);
  if (llvm::Triple(Target.Triple).isX86()) {
    if (llvm::Function *Far = Code->getFunction(Name + ".body.far"))
      writePastCaches(*Far);
    if (llvm::Function *Body = Code->getFunction(Name + ".body");
        Body && isFar(*Body, Target))
      writePastCaches(*Body);
  }
  if (shouldDump("ir"))
    Code->print(llvm::errs(), nullptr);
  if (shouldDump("asm")) {
    llvm::SmallVector<char, 0> Text;
    auto Copy = llvm::CloneModule(*Code);
    if (succeeded(
            write(*Copy, *Machine, llvm::CodeGenFileType::AssemblyFile, Text)))
      llvm::errs() << StringRef(Text.data(), Text.size());
  }

  llvm::SmallVector<char, 0> Bytes;
  if (failed(write(*Code, *Machine, llvm::CodeGenFileType::ObjectFile, Bytes)))
    return failure();
  Object.assign(Bytes.begin(), Bytes.end());
  return success();
}

/// Compile the steps \p First to \p Last of the only slot.
void compileSteps(void *const *Slots, const int64_t *, int64_t First,
                  int64_t Last) {
  auto *Steps = static_cast<std::unique_ptr<StepCompiler> *>(Slots[0]);
  for (int64_t I = First; I < Last; ++I) {
    // Each thread has a last error of its own.
    if (failed(Steps[I]->compile()))
      Steps[I]->Error = getLastError();
  }
}

} // namespace

LogicalResult emitObjects(ModuleOp Mod, const TargetInfo &Target,
                          CompiledKernel &P) {
  // Each step gets a module of its own, and the passes run on all of them at
  // the same time.
  llvm::StringMap<std::pair<ModuleOp, int64_t>> Parts;
  for (auto Func : llvm::to_vector(Mod.getOps<func::FuncOp>())) {
    int64_t Units = Func->getAttrOfType<IntegerAttr>(mark::Units).getInt();
    if (Func->hasAttr(mark::UnitTerms))
      Units = 0;
    addHints(Func);
    for (StringRef Name : {mark::Step, mark::Units, mark::Work, mark::WorkTerms,
                           mark::UnitTerms, mark::MostUnits, mark::Batch})
      Func->removeAttr(Name);

    auto Part = ModuleOp::create(Func.getLoc());
    Mod.push_back(Part);
    Func->remove();
    Part.push_back(Func);
    if (!Target.IsGPU && failed(useLibrary(Part)))
      return failure();
    Parts[Func.getName()] = {Part, Units};
  }
  if (failed(lowerToLLVM(Mod, Target)))
    return failure();
  dump(Mod, "llvm");

  startLLVM(Target);
  P.Objects.resize(P.Names.size());
  std::vector<std::unique_ptr<StepCompiler>> Steps;
  for (auto [Name, Object] : llvm::zip(P.Names, P.Objects)) {
    auto [Part, Units] = Parts.at(Name);
    Steps.push_back(std::make_unique<StepCompiler>(Target, Name, Object));
    if (failed(Steps.back()->translate(Part, Units)))
      return failure();
  }

  void *Slot = Steps.data();
  int64_t Count = int64_t(Steps.size());
  if (shouldDump("ir") || shouldDump("asm"))
    compileSteps(&Slot, nullptr, 0, Count);
  else
    runInParallel(compileSteps, &Slot, nullptr, Count, Count * 5'000'000,
                  Target.IsGPU ? getNumCores() : Target.NumCores);

  for (const auto &Step : Steps) {
    if (!Step->Error.empty())
      return reportError("%s", Step->Error.c_str());
  }
  return success();
}

} // namespace yo
