/* Compilation of a kernel, with the caches around.
   SPDX-License-Identifier: MIT  */

#include "gen.h"

#include <cstdlib>
#include <map>

#include "cache.h"
#include "core.h"
#include "err.h"
#include "stamp.h"

#include "llvm-c/Core.h"
#include "llvm/Support/xxhash.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/AllInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace yo {

namespace {

/* Add DEF and all definitions that it calls to MODULE.  */
void collect(Operation *def, ModuleOp module, SymbolTable &table)
{
    auto name = SymbolTable::getSymbolName(def);
    if (module.lookupSymbol(name))
        return;

    Operation *copy = def->clone();
    module.push_back(copy);

    /* Nobody needs a definition after its calls are replaced by its body.  */
    if (isa<DefOp>(copy))
        SymbolTable::setSymbolVisibility(copy,
                                         SymbolTable::Visibility::Private);

    def->walk([&](CallOp call) {
        collect(table.lookup(call.getCallee()), module, table);
    });
}

/* Replace names and the numbers of axes in MODULE by new ones.  Then they do not
   depend on what else is in the context.  */
void rename(ModuleOp module)
{
    unsigned next = 0;
    for (Operation &op : *module.getBody()) {
        std::string name = (Twine(isa<KernOp>(op) ? "k" : "d") +
                            Twine(next++))
                               .str();
        auto attr = StringAttr::get(module.getContext(), name);
        (void)SymbolTable::replaceAllSymbolUses(&op, attr, module);
        SymbolTable::setSymbolName(&op, attr);
    }

    /* The order of axes stays, as it is the order of loops.  */
    std::map<uint64_t, uint64_t> numbers;
    module.walk([&](AxisOp axis) { numbers[axis.getId()] = 0; });

    uint64_t count = 0;
    for (auto &entry : numbers)
        entry.second = count++;
    module.walk([&](AxisOp axis) { axis.setId(numbers[axis.getId()]); });
}

/* Return a module with the kernel D and all that it needs.  */
OwningOpRef<ModuleOp> isolate(yo_def *d)
{
    OwningOpRef<ModuleOp> module =
        ModuleOp::create(UnknownLoc::get(&d->ctx->mlir));
    SymbolTable table(*d->ctx->module);

    collect(d->func, *module, table);
    rename(*module);

    return module;
}

/* Return the key of MODULE compiled for TARGET.  Equal kernels have the same
   key in all processes.  */
std::string keyof(ModuleOp module, const Target &target)
{
    std::string text;
    llvm::raw_string_ostream stream(text);

    unsigned major, minor, patch;
    LLVMGetVersion(&major, &minor, &patch);

    stream << YO_STAMP << '|' << major << '.' << minor << '.' << patch << '|'
           << target.triple << '|' << target.cpu << '|'
           << target.features << '|' << target.vectorbits << '|'
           << target.vectormath << '|'
           << target.cache1 << '|' << target.cache2 << '|'
           << target.cores << '|';
    module.print(stream, OpPrintingFlags().elideLargeElementsAttrs(INT64_MAX));

    llvm::XXH128_hash_t hash = llvm::xxh3_128bits(
        ArrayRef(reinterpret_cast<const uint8_t *>(text.data()), text.size()));
    char key[33];
    snprintf(key, sizeof key, "%016llx%016llx",
             static_cast<unsigned long long>(hash.high64),
             static_cast<unsigned long long>(hash.low64));

    return key;
}

/* Run the passes that ADD adds.  */
LogicalResult runpasses(ModuleOp module, const char *stage,
                        llvm::function_ref<void(OpPassManager &)> add)
{
    PassManager pm(module.getContext());
    pm.enableVerifier(yo_flag("YOPI_VERIFY"));
    add(pm);

    LogicalResult done = pm.run(module);
    dump(module, stage);

    return done;
}

void tidy(OpPassManager &pm)
{
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
}

/* Compile MODULE to P.  */
LogicalResult compile(ModuleOp module, const Target &target, Program &p)
{
    dump(module, "yo");

    auto high = [&](OpPassManager &pm) {
        pm.addPass(createInlinerPass());
        pm.addPass(createSymbolDCEPass());
        tidy(pm);
        pm.addPass(newable(target));
        pm.addPass(newlower());
        tidy(pm);
        pm.addNestedPass<func::FuncOp>(newfuse(target));
        tidy(pm);
    };
    auto steps = [&](OpPassManager &pm) {
        pm.addPass(newcut(target));
        pm.addPass(newplace());
        pm.addPass(createCSEPass());
        pm.addNestedPass<func::FuncOp>(target.isgpu ? newitem()
                                                    : newtile(target));
    };
    auto low = [&](OpPassManager &pm) {
        OpPassManager &f = pm.nest<func::FuncOp>();
        tidy(f);
        f.addPass(newvector());
        tidy(f);
        f.addPass(newsettle());
        tidy(f);
        f.addPass(newflat(target));
        tidy(f);
        f.addPass(newfunc(target));
        f.addPass(createLoopInvariantCodeMotionPass());
        if (!target.isgpu)
            f.addPass(newfetch());
        f.addPass(newbits());
        f.addPass(newlanes());
    };

    if (failed(runpasses(module, "linalg", high)) ||
        failed(runpasses(module, "step", steps)))
        return failure();

    for (auto func : llvm::to_vector(module.getOps<func::FuncOp>())) {
        if (func->hasAttr(mark::step))
            continue;
        if (writeplan(func, p))
            return failure();
        func.erase();
    }
    for (auto data : llvm::to_vector(module.getOps<memref::GlobalOp>()))
        data.erase();

    if (failed(runpasses(module, "loop", low)))
        return failure();

    return success(p.names.empty() || !emit(module, target, p));
}

/* Compile MODULE, and report problems with yo_error.  */
std::unique_ptr<Program> compilenew(ModuleOp module, const Target &target)
{
    auto p = std::make_unique<Program>();
    std::string text, before = yo_error();

    ScopedDiagnosticHandler handler(module.getContext(), [&](Diagnostic &d) {
        if (d.getSeverity() == DiagnosticSeverity::Error && text.empty())
            text = d.str();
        return success();
    });

    if (succeeded(compile(module, target, *p)))
        return p;
    if (!text.empty())
        yo_fail("the kernel cannot be compiled: %s", text.c_str());
    else if (before == yo_error())
        yo_fail("internal: the compiler failed without a reason");

    return nullptr;
}

/* Get the program of MODULE from the disk, or compile it.  */
std::unique_ptr<Program> obtain(ModuleOp module, const Target &target,
                                const std::string &key)
{
    if (auto bytes = loadcache(key)) {
        if (auto p = unpack(*bytes))
            return p;
    }

    auto p = compilenew(module, target);
    if (p)
        savecache(key, pack(*p));

    return p;
}

/* Bring P to the device of C.  */
int install(yo_ctx *c, Program &p)
{
    Device &device = *c->device;

    if (!p.names.empty() && !(p.code = device.load(p.object, p.names)))
        return -1;
    p.object = {};

    if (p.constants.empty())
        return 0;

    p.data = device.allocate(p.constants.size());
    if (!p.data)
        return yo_fail("there is no memory for the constants of a kernel");

    return device.write(p.data, p.constants.data(), p.constants.size());
}

} // namespace

const DialectRegistry &dialects()
{
    static const DialectRegistry all = [] {
        DialectRegistry r;

        r.insert<YoDialect, affine::AffineDialect, arith::ArithDialect,
                 bufferization::BufferizationDialect, func::FuncDialect,
                 linalg::LinalgDialect, math::MathDialect,
                 memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
                 ub::UBDialect, vector::VectorDialect, x86::X86Dialect>();
        arith::registerBufferizableOpInterfaceExternalModels(r);
        linalg::registerAllDialectInterfaceImplementations(r);
        scf::registerBufferizableOpInterfaceExternalModels(r);
        tensor::registerBufferizableOpInterfaceExternalModels(r);
        tensor::registerInferTypeOpInterfaceExternalModels(r);
        tensor::registerSubsetOpInterfaceExternalModels(r);
        tensor::registerTilingInterfaceExternalModels(r);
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

bool wantsdump(StringRef stage)
{
    const char *want = getenv("YOPI_DUMP");

    return want && (StringRef(want) == "all" || StringRef(want).contains(stage));
}

void dump(Operation *op, StringRef stage)
{
    if (wantsdump(stage))
        llvm::errs() << "// " << stage << '\n' << *op << '\n';
}

Program *build(yo_def *d)
{
    if (d->program)
        return d->program;
    if (closedef(d))
        return nullptr;

    yo_ctx *c = d->ctx;
    const Target &target = c->device->target;
    OwningOpRef<ModuleOp> module = isolate(d);
    std::string key = keyof(*module, target);

    for (auto &p : c->programs) {
        if (p->key == key)
            return d->program = p.get();
    }

    auto p = obtain(*module, target, key);
    if (!p || install(c, *p))
        return nullptr;

    p->key = key;
    d->program = p.get();
    c->programs.push_back(std::move(p));

    return d->program;
}

} // namespace yo
