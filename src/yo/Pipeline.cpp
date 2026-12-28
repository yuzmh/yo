//===- Pipeline.cpp - Runs the stages of the compiler ---------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Pipeline.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/AllInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "yo/Impl.h"
#include "yo/Stamp.h"
#include "yo/Support/Cache.h"
#include "yo/Support/Error.h"
#include "yo/Support/Host.h"
#include "llvm-c/Core.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/xxhash.h"
#include <cstdlib>
#include <map>

using namespace mlir;
using namespace yo::detail;

namespace yo {

namespace {

/// Add \p Def and all definitions that it calls to \p Mod.
void collect(Operation *Def, ModuleOp Mod, SymbolTable &Table) {
  auto Name = SymbolTable::getSymbolName(Def);
  if (Mod.lookupSymbol(Name))
    return;

  Operation *Copy = Def->clone();
  Mod.push_back(Copy);

  // Nobody needs a definition after its calls are replaced by its body.
  if (isa<DefOp>(Copy))
    SymbolTable::setSymbolVisibility(Copy, SymbolTable::Visibility::Private);

  Def->walk([&](CallOp Call) {
    collect(Table.lookup(Call.getCallee()), Mod, Table);
  });
}

/// Replace names and the numbers of axes in \p Mod by new ones. Then they do
/// not depend on what else is in the context.
void rename(ModuleOp Mod) {
  unsigned Next = 0;
  for (Operation &Op : *Mod.getBody()) {
    std::string Name =
        (Twine(isa<KernOp>(Op) ? "k" : "d") + Twine(Next++)).str();
    auto Attr = StringAttr::get(Mod.getContext(), Name);
    (void)SymbolTable::replaceAllSymbolUses(&Op, Attr, Mod);
    SymbolTable::setSymbolName(&Op, Attr);
  }

  // The order of axes stays, as it is the order of loops.
  std::map<uint64_t, uint64_t> Numbers;
  Mod.walk([&](AxisOp Axis) { Numbers[Axis.getId()] = 0; });

  uint64_t Count = 0;
  for (auto &Entry : Numbers)
    Entry.second = Count++;
  Mod.walk([&](AxisOp Axis) { Axis.setId(Numbers[Axis.getId()]); });
}

/// Return a module with the kernel \p K and all that it needs.
OwningOpRef<ModuleOp> isolate(FunctionImpl &K) {
  OwningOpRef<ModuleOp> Mod = ModuleOp::create(UnknownLoc::get(&K.Ctx.MLIRCtx));
  SymbolTable Table(*K.Ctx.Module);

  collect(K.Func, *Mod, Table);
  rename(*Mod);

  return Mod;
}

/// Return the key of \p Mod compiled for \p Target. Equal kernels have the same
/// key in all processes.
std::string getKey(ModuleOp Mod, const TargetInfo &Target) {
  std::string Text;
  llvm::raw_string_ostream Stream(Text);

  unsigned Major, Minor, Patch;
  LLVMGetVersion(&Major, &Minor, &Patch);

  Stream << YO_STAMP << '|' << Major << '.' << Minor << '.' << Patch << '|'
         << getTargetName(Target) << '|' << Target.VectorBits << '|'
         << Target.L1Bytes << '|' << Target.L2Bytes << '|' << Target.L3Bytes
         << '|' << Target.NumCores << '|';
  Mod.print(Stream, OpPrintingFlags().elideLargeElementsAttrs(INT64_MAX));

  llvm::XXH128_hash_t Hash = llvm::xxh3_128bits(
      ArrayRef(reinterpret_cast<const uint8_t *>(Text.data()), Text.size()));
  char Key[33];
  snprintf(Key, sizeof Key, "%016llx%016llx",
           static_cast<unsigned long long>(Hash.high64),
           static_cast<unsigned long long>(Hash.low64));

  return Key;
}

/// Runs a stage as a pass of MLIR.
template <typename OpT>
class StagePass : public PassWrapper<StagePass<OpT>, OperationPass<OpT>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StagePass)

  using RunFn = LogicalResult(OpT, const TargetInfo &);

  StagePass(RunFn *Run, const TargetInfo &Target) : Run(Run), Target(Target) {}

  void runOnOperation() final {
    if (failed(Run(this->getOperation(), Target)))
      this->signalPassFailure();
  }

private:
  RunFn *Run;
  const TargetInfo &Target;
};

template <typename OpT>
std::unique_ptr<Pass> createStage(LogicalResult (*Run)(OpT, const TargetInfo &),
                                  const TargetInfo &Target) {
  return std::make_unique<StagePass<OpT>>(Run, Target);
}

/// Run the passes that \p Add adds.
LogicalResult runPasses(ModuleOp Mod, const char *Stage,
                        llvm::function_ref<void(OpPassManager &)> Add) {
  PassManager PM(Mod.getContext());
  PM.enableVerifier(isFlagSet("YO_VERIFY"));
  Add(PM);

  LogicalResult Done = PM.run(Mod);
  dump(Mod, Stage);

  return Done;
}

void addCleanup(OpPassManager &PM) {
  PM.addPass(createCanonicalizerPass());
  PM.addPass(createCSEPass());
}

/// Threads for the passes of MLIR, which run on several steps at once. They
/// only exist while a kernel is compiled.
class PassThreads {
public:
  PassThreads(MLIRContext &C, unsigned Count)
      : C(C), Pool(llvm::hardware_concurrency(Count)) {
    C.setThreadPool(Pool);
  }
  ~PassThreads() { C.disableMultithreading(); }

private:
  MLIRContext &C;
  llvm::DefaultThreadPool Pool;
};

/// Compile \p Mod to \p P.
LogicalResult compile(ModuleOp Mod, const TargetInfo &Target,
                      CompiledKernel &P) {
  dump(Mod, "yo");
  Mod.getContext()->loadAllAvailableDialects();

  auto Stage = [&](auto *Run) { return createStage(Run, Target); };
  auto High = [&](OpPassManager &PM) {
    PM.addPass(createInlinerPass());
    PM.addPass(createSymbolDCEPass());
    addCleanup(PM);
    PM.addPass(Stage(checkTypes));
    PM.addPass(Stage(lowerToLinalg));
    addCleanup(PM);
    OpPassManager &F = PM.nest<func::FuncOp>();
    F.addPass(Stage(fuseLoops));
    if (!Target.IsGPU)
      F.addPass(Stage(countBits));
    F.addPass(Stage(packOperands));
    F.addPass(Stage(splitSums));
    if (!Target.IsGPU)
      F.addPass(Stage(widenSums));
    addCleanup(PM);
  };
  auto Steps = [&](OpPassManager &PM) {
    PM.addPass(Stage(cutSteps));
    PM.addPass(Stage(bufferizeKernels));
    PM.addPass(createCSEPass());
    PM.addNestedPass<func::FuncOp>(
        Stage(Target.IsGPU ? distributeItems : tileLoops));
  };
  auto Low = [&](OpPassManager &PM) {
    OpPassManager &F = PM.nest<func::FuncOp>();
    addCleanup(F);
    F.addPass(Stage(vectorizeLoops));
    addCleanup(F);
    F.addPass(Stage(bufferizeSteps));
    addCleanup(F);
    F.addPass(Stage(flattenLoops));
    addCleanup(F);
    F.addPass(Stage(lowerMath));
    F.addPass(createLoopInvariantCodeMotionPass());
    if (!Target.IsGPU)
      F.addPass(Stage(prefetchRows));
    F.addPass(Stage(packBits));
    if (!Target.IsGPU)
      F.addPass(Stage(pairProducts));
    F.addPass(Stage(splitVectors));
  };

  if (failed(runPasses(Mod, "linalg", High)) ||
      failed(runPasses(Mod, "step", Steps)))
    return failure();

  for (auto Func : llvm::to_vector(Mod.getOps<func::FuncOp>())) {
    if (Func->hasAttr(mark::Step))
      continue;
    if (failed(writeCommands(Func, Target, P)))
      return failure();
    Func.erase();
  }
  for (auto Data : llvm::to_vector(Mod.getOps<memref::GlobalOp>()))
    Data.erase();
  if (P.Names.empty())
    return success();

  constexpr size_t LeastSteps = 2;
  std::optional<PassThreads> Threads;
  unsigned Count = Target.IsGPU ? getNumCores() : Target.NumCores;
  if (P.Names.size() >= LeastSteps && Count > 1)
    Threads.emplace(*Mod.getContext(), Count);

  if (failed(runPasses(Mod, "loop", Low)))
    return failure();

  return emitObjects(Mod, Target, P);
}

/// Compile \p Mod, and report problems as the last error.
std::unique_ptr<CompiledKernel> compileNew(ModuleOp Mod,
                                           const TargetInfo &Target) {
  auto P = std::make_unique<CompiledKernel>();
  std::string Text, Before = getLastError();

  ScopedDiagnosticHandler Handler(Mod.getContext(), [&](Diagnostic &D) {
    if (D.getSeverity() == DiagnosticSeverity::Error && Text.empty())
      Text = D.str();
    return success();
  });

  if (succeeded(compile(Mod, Target, *P)))
    return P;
  if (!Text.empty())
    reportError("the kernel cannot be compiled: %s", Text.c_str());
  else if (Before == getLastError())
    reportError("internal: the compiler failed without a reason");
  return nullptr;
}

/// Get the program of \p Mod from the disk, or compile it.
std::unique_ptr<CompiledKernel> findOrCompile(ModuleOp Mod,
                                              const TargetInfo &Target,
                                              const std::string &Key,
                                              bool UseDiskCache) {
  if (!UseDiskCache)
    return compileNew(Mod, Target);
  if (auto Bytes = loadFromCache(Key)) {
    if (auto P = unpack(*Bytes))
      return P;
  }

  auto P = compileNew(Mod, Target);
  if (P)
    saveToCache(Key, pack(*P));

  return P;
}

} // namespace

LogicalResult install(ContextImpl &Ctx, CompiledKernel &P) {
  Device &Dev = *Ctx.Dev;

  if (!P.Names.empty()) {
    P.Code = Dev.load(P.Objects, P.Names);
    if (!P.Code)
      return failure();
  }

  if (P.Constants.empty())
    return success();

  P.Data = Dev.allocate(P.Constants.size());
  if (!P.Data)
    return reportError("there is no memory for the constants of a kernel");

  return Dev.write(P.Data, P.Constants.data(), P.Constants.size());
}

const DialectRegistry &getDialects() {
  static const DialectRegistry All = [] {
    DialectRegistry R;

    R.insert<YoDialect, affine::AffineDialect, arith::ArithDialect,
             bufferization::BufferizationDialect, func::FuncDialect,
             linalg::LinalgDialect, math::MathDialect, memref::MemRefDialect,
             scf::SCFDialect, tensor::TensorDialect, ub::UBDialect,
             vector::VectorDialect, x86::X86Dialect>();
    affine::registerValueBoundsOpInterfaceExternalModels(R);
    arith::registerBufferizableOpInterfaceExternalModels(R);
    arith::registerValueBoundsOpInterfaceExternalModels(R);
    linalg::registerAllDialectInterfaceImplementations(R);
    scf::registerBufferizableOpInterfaceExternalModels(R);
    scf::registerValueBoundsOpInterfaceExternalModels(R);
    tensor::registerBufferizableOpInterfaceExternalModels(R);
    tensor::registerInferTypeOpInterfaceExternalModels(R);
    tensor::registerSubsetOpInterfaceExternalModels(R);
    tensor::registerTilingInterfaceExternalModels(R);
    tensor::registerValueBoundsOpInterfaceExternalModels(R);
    vector::registerBufferizableOpInterfaceExternalModels(R);
    vector::registerSubsetOpInterfaceExternalModels(R);
    arith::registerConvertArithToLLVMInterface(R);
    cf::registerConvertControlFlowToLLVMInterface(R);
    registerConvertMemRefToLLVMInterface(R);
    ub::registerConvertUBToLLVMInterface(R);
    registerBuiltinDialectTranslation(R);
    registerLLVMDialectTranslation(R);

    return R;
  }();

  return All;
}

std::string getTargetName(const TargetInfo &Target) {
  return Target.Triple + '|' + Target.CPU + '|' + Target.Features + '|' +
         std::to_string(Target.HasVectorMath);
}

bool shouldDump(StringRef Stage) {
  const char *Want = getenv("YO_DUMP");

  return Want && (StringRef(Want) == "all" || StringRef(Want).contains(Stage));
}

void dump(Operation *Op, StringRef Stage) {
  if (shouldDump(Stage))
    llvm::errs() << "// " << Stage << '\n' << *Op << '\n';
}

CompiledKernel *compileKernel(FunctionImpl &K) {
  if (K.Program)
    return K.Program;
  if (failed(K.close()))
    return nullptr;

  ContextImpl &Ctx = K.Ctx;
  const TargetInfo &Target = Ctx.Dev->Target;
  OwningOpRef<ModuleOp> Mod = isolate(K);
  std::string Key = getKey(*Mod, Target);

  for (auto &P : Ctx.Programs) {
    if (P->Key == Key)
      return K.Program = P.get();
  }

  auto P = findOrCompile(*Mod, Target, Key, Ctx.UseDiskCache);
  if (!P || failed(install(Ctx, *P)))
    return nullptr;

  P->Key = Key;
  K.Program = P.get();
  Ctx.Programs.push_back(std::move(P));

  return K.Program;
}

} // namespace yo
