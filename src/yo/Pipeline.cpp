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
void collect(Operation *def, ModuleOp mod, SymbolTable &table) {
  auto name = SymbolTable::getSymbolName(def);
  if (mod.lookupSymbol(name))
    return;

  Operation *copy = def->clone();
  mod.push_back(copy);

  // Nobody needs a definition after its calls are replaced by its body.
  if (isa<DefOp>(copy))
    SymbolTable::setSymbolVisibility(copy, SymbolTable::Visibility::Private);

  def->walk([&](CallOp call) {
    collect(table.lookup(call.getCallee()), mod, table);
  });
}

/// Replace names and the numbers of axes in \p Mod by new ones. Then they do
/// not depend on what else is in the context.
void rename(ModuleOp mod) {
  unsigned next = 0;
  for (Operation &op : *mod.getBody()) {
    std::string name =
        (Twine(isa<KernOp>(op) ? "k" : "d") + Twine(next++)).str();
    auto attr = StringAttr::get(mod.getContext(), name);
    (void)SymbolTable::replaceAllSymbolUses(&op, attr, mod);
    SymbolTable::setSymbolName(&op, attr);
  }

  // The order of axes stays, as it is the order of loops.
  std::map<uint64_t, uint64_t> numbers;
  mod.walk([&](AxisOp axis) { numbers[axis.getId()] = 0; });

  uint64_t count = 0;
  for (auto &entry : numbers)
    entry.second = count++;
  mod.walk([&](AxisOp axis) { axis.setId(numbers[axis.getId()]); });
}

/// Return a module with the kernel \p K and all that it needs.
OwningOpRef<ModuleOp> isolate(FunctionImpl &k) {
  OwningOpRef<ModuleOp> mod = ModuleOp::create(UnknownLoc::get(&k.Ctx.MLIRCtx));
  SymbolTable table(*k.Ctx.Module);

  collect(k.Func, *mod, table);
  rename(*mod);

  return mod;
}

/// Return the key of \p Mod compiled for \p Target. Equal kernels have the same
/// key in all processes.
std::string get_key(ModuleOp mod, const TargetInfo &target) {
  std::string text;
  llvm::raw_string_ostream stream(text);

  unsigned major, minor, patch;
  LLVMGetVersion(&major, &minor, &patch);

  stream << YO_STAMP << '|' << major << '.' << minor << '.' << patch << '|'
         << get_target_name(target) << '|' << target.VectorBits << '|'
         << target.L1Bytes << '|' << target.L2Bytes << '|' << target.L3Bytes
         << '|' << target.NumCores << '|';
  mod.print(stream, OpPrintingFlags().elideLargeElementsAttrs(INT64_MAX));

  llvm::XXH128_hash_t hash = llvm::xxh3_128bits(
      ArrayRef(reinterpret_cast<const uint8_t *>(text.data()), text.size()));
  char key[33];
  snprintf(key, sizeof key, "%016llx%016llx",
           static_cast<unsigned long long>(hash.high64),
           static_cast<unsigned long long>(hash.low64));

  return key;
}

/// Runs a stage as a pass of MLIR.
template <typename op_t>
class stage_pass : public PassWrapper<stage_pass<op_t>, OperationPass<op_t>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(stage_pass)

  using run_fn = LogicalResult(op_t, const TargetInfo &);

  stage_pass(run_fn *run, const TargetInfo &target) : run(run), target(target) {}

  void runOnOperation() final {
    if (failed(run(this->getOperation(), target)))
      this->signalPassFailure();
  }

private:
  run_fn *run;
  const TargetInfo &target;
};

template <typename op_t>
std::unique_ptr<Pass> create_stage(LogicalResult (*run)(op_t, const TargetInfo &),
                                  const TargetInfo &target) {
  return std::make_unique<stage_pass<op_t>>(run, target);
}

/// Run the passes that \p Add adds.
LogicalResult run_passes(ModuleOp mod, const char *stage,
                        llvm::function_ref<void(OpPassManager &)> add) {
  PassManager pm(mod.getContext());
  pm.enableVerifier(isFlagSet("YO_VERIFY"));
  add(pm);

  LogicalResult done = pm.run(mod);
  dump(mod, stage);

  return done;
}

void add_cleanup(OpPassManager &pm) {
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

/// Threads for the passes of MLIR, which run on several steps at once. They
/// only exist while a kernel is compiled.
class pass_threads {
public:
  pass_threads(MLIRContext &c, unsigned count)
      : c(c), pool(llvm::hardware_concurrency(count)) {
    c.setThreadPool(pool);
  }
  ~pass_threads() { c.disableMultithreading(); }

private:
  MLIRContext &c;
  llvm::DefaultThreadPool pool;
};

/// Compile \p Mod to \p P.
LogicalResult compile(ModuleOp mod, const TargetInfo &target,
                      CompiledKernel &p) {
  dump(mod, "yo");
  mod.getContext()->loadAllAvailableDialects();

  auto stage = [&](auto *run) { return create_stage(run, target); };
  auto high = [&](OpPassManager &pm) {
    pm.addPass(createInlinerPass());
    pm.addPass(createSymbolDCEPass());
    add_cleanup(pm);
    pm.addPass(stage(check_types));
    pm.addPass(stage(lower_to_linalg));
    add_cleanup(pm);
    OpPassManager &f = pm.nest<func::FuncOp>();
    f.addPass(stage(fuse_loops));
    if (!target.IsGPU)
      f.addPass(stage(count_bits));
    f.addPass(stage(pack_operands));
    f.addPass(stage(split_sums));
    if (!target.IsGPU)
      f.addPass(stage(widen_sums));
    add_cleanup(pm);
  };
  auto steps = [&](OpPassManager &pm) {
    pm.addPass(stage(cut_steps));
    pm.addPass(stage(bufferize_kernels));
    pm.addPass(createCSEPass());
    pm.addNestedPass<func::FuncOp>(
        stage(target.IsGPU ? distribute_items : tile_loops));
  };
  auto low = [&](OpPassManager &pm) {
    OpPassManager &f = pm.nest<func::FuncOp>();
    add_cleanup(f);
    f.addPass(stage(vectorize_loops));
    add_cleanup(f);
    f.addPass(stage(bufferize_steps));
    add_cleanup(f);
    f.addPass(stage(flatten_loops));
    add_cleanup(f);
    f.addPass(stage(lower_math));
    f.addPass(createLoopInvariantCodeMotionPass());
    if (!target.IsGPU)
      f.addPass(stage(prefetch_rows));
    f.addPass(stage(pack_bits));
    if (!target.IsGPU)
      f.addPass(stage(pair_products));
    f.addPass(stage(split_vectors));
  };

  if (failed(run_passes(mod, "linalg", high)) ||
      failed(run_passes(mod, "step", steps)))
    return failure();

  for (auto func : llvm::to_vector(mod.getOps<func::FuncOp>())) {
    if (func->hasAttr(mark::step))
      continue;
    if (failed(write_commands(func, target, p)))
      return failure();
    func.erase();
  }
  for (auto data : llvm::to_vector(mod.getOps<memref::GlobalOp>()))
    data.erase();
  if (p.Names.empty())
    return success();

  constexpr size_t least_steps = 2;
  std::optional<pass_threads> threads;
  unsigned count = target.IsGPU ? getNumCores() : target.NumCores;
  if (p.Names.size() >= least_steps && count > 1)
    threads.emplace(*mod.getContext(), count);

  if (failed(run_passes(mod, "loop", low)))
    return failure();

  return emit_objects(mod, target, p);
}

/// Compile \p Mod, and report problems as the last error.
std::unique_ptr<CompiledKernel> compile_new(ModuleOp mod,
                                           const TargetInfo &target) {
  auto p = std::make_unique<CompiledKernel>();
  std::string text, before = getLastError();

  ScopedDiagnosticHandler handler(mod.getContext(), [&](Diagnostic &d) {
    if (d.getSeverity() == DiagnosticSeverity::Error && text.empty())
      text = d.str();
    return success();
  });

  if (succeeded(compile(mod, target, *p)))
    return p;
  if (!text.empty())
    reportError("the kernel cannot be compiled: %s", text.c_str());
  else if (before == getLastError())
    reportError("internal: the compiler failed without a reason");
  return nullptr;
}

/// Get the program of \p Mod from the disk, or compile it.
std::unique_ptr<CompiledKernel> find_or_compile(ModuleOp mod,
                                              const TargetInfo &target,
                                              const std::string &key,
                                              bool use_disk_cache) {
  if (!use_disk_cache)
    return compile_new(mod, target);
  if (auto bytes = loadFromCache(key)) {
    if (auto p = unpack(*bytes))
      return p;
  }

  auto p = compile_new(mod, target);
  if (p)
    saveToCache(key, pack(*p));

  return p;
}

} // namespace

LogicalResult install(ContextImpl &ctx, CompiledKernel &p) {
  Device &dev = *ctx.Dev;

  if (!p.Names.empty()) {
    p.Code = dev.load(p.Objects, p.Names);
    if (!p.Code)
      return failure();
  }

  if (p.Constants.empty())
    return success();

  p.Data = dev.allocate(p.Constants.size());
  if (!p.Data)
    return reportError("there is no memory for the constants of a kernel");

  return dev.write(p.Data, p.Constants.data(), p.Constants.size());
}

const DialectRegistry &get_dialects() {
  static const DialectRegistry all = [] {
    DialectRegistry r;

    r.insert<YoDialect, affine::AffineDialect, arith::ArithDialect,
             bufferization::BufferizationDialect, func::FuncDialect,
             linalg::LinalgDialect, math::MathDialect, memref::MemRefDialect,
             scf::SCFDialect, tensor::TensorDialect, ub::UBDialect,
             vector::VectorDialect, x86::X86Dialect>();
    affine::registerValueBoundsOpInterfaceExternalModels(r);
    arith::registerBufferizableOpInterfaceExternalModels(r);
    arith::registerValueBoundsOpInterfaceExternalModels(r);
    linalg::registerAllDialectInterfaceImplementations(r);
    scf::registerBufferizableOpInterfaceExternalModels(r);
    scf::registerValueBoundsOpInterfaceExternalModels(r);
    tensor::registerBufferizableOpInterfaceExternalModels(r);
    tensor::registerInferTypeOpInterfaceExternalModels(r);
    tensor::registerSubsetOpInterfaceExternalModels(r);
    tensor::registerTilingInterfaceExternalModels(r);
    tensor::registerValueBoundsOpInterfaceExternalModels(r);
    vector::registerBufferizableOpInterfaceExternalModels(r);
    vector::registerSubsetOpInterfaceExternalModels(r);
    arith::registerConvertArithToLLVMInterface(r);
    cf::registerConvertControlFlowToLLVMInterface(r);
    registerConvertMemRefToLLVMInterface(r);
    ub::registerConvertUBToLLVMInterface(r);
    registerBuiltinDialectTranslation(r);
    registerLLVMDialectTranslation(r);

    return r;
  }();

  return all;
}

std::string get_target_name(const TargetInfo &target) {
  return target.Triple + '|' + target.CPU + '|' + target.Features + '|' +
         std::to_string(target.HasVectorMath);
}

bool should_dump(StringRef stage) {
  const char *want = getenv("YO_DUMP");

  return want && (StringRef(want) == "all" || StringRef(want).contains(stage));
}

void dump(Operation *op, StringRef stage) {
  if (should_dump(stage))
    llvm::errs() << "// " << stage << '\n' << *op << '\n';
}

CompiledKernel *compile_kernel(FunctionImpl &k) {
  if (k.Program)
    return k.Program;
  if (failed(k.close()))
    return nullptr;

  ContextImpl &ctx = k.Ctx;
  const TargetInfo &target = ctx.Dev->Target;
  OwningOpRef<ModuleOp> mod = isolate(k);
  std::string key = get_key(*mod, target);

  for (auto &p : ctx.Programs) {
    if (p->Key == key)
      return k.Program = p.get();
  }

  auto p = find_or_compile(*mod, target, key, ctx.UseDiskCache);
  if (!p || failed(install(ctx, *p)))
    return nullptr;

  p->Key = key;
  k.Program = p.get();
  ctx.Programs.push_back(std::move(p));

  return k.Program;
}

} // namespace yo
