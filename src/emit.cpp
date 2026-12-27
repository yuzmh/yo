/* From steps to an object file.
   SPDX-License-Identifier: MIT

   Each step has a body, and a function around it that the device calls.  */

#include "gen.h"

#include "err.h"
#include "ir.h"

#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/Cloning.h"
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

using namespace mlir;

namespace yo {

namespace {

/* Tell LLVM what is known about the pointers of FUNC.  */
void addhints(func::FuncOp func)
{
    MLIRContext *c = func.getContext();
    Builder b(c);
    unsigned count = func.getNumArguments();
    unsigned out = 0;

    for (BlockArgument arg : func.getArguments()) {
        if (isa<MemRefType>(arg.getType()))
            out = arg.getArgNumber();
    }

    for (unsigned i = 0; i < count; i++) {
        func.setArgAttr(i, "llvm.noundef", b.getUnitAttr());

        auto type = dyn_cast<MemRefType>(func.getArgument(i).getType());
        if (!type)
            continue;

        int64_t bytes = type.getNumElements() * type.getElementTypeBitWidth();
        func.setArgAttr(i, "llvm.noalias", b.getUnitAttr());
        func.setArgAttr(i, "llvm.nonnull", b.getUnitAttr());
        func.setArgAttr(i, "llvm.align", b.getI64IntegerAttr(64));
        func.setArgAttr(i, "llvm.dereferenceable",
                        b.getI64IntegerAttr(bytes / 8));
        if (i != out)
            func.setArgAttr(i, "llvm.readonly", b.getUnitAttr());
    }
}

/* Replace OP on a long double by a call of the C library, whose name is the one
   of the operation with an L.  */
void calllong(ModuleOp module, Operation *op)
{
    std::string name = (op->getName().stripDialect() + "l").str();
    OpBuilder b = OpBuilder::atBlockEnd(module.getBody());

    if (!module.lookupSymbol(name))
        func::FuncOp::create(b, op->getLoc(), name,
                             b.getFunctionType(op->getOperandTypes(),
                                               op->getResultTypes()))
            .setPrivate();

    b.setInsertionPoint(op);
    op->replaceAllUsesWith(func::CallOp::create(
        b, op->getLoc(), name, op->getResultTypes(), op->getOperands()));
    op->erase();
}

/* Let the C library compute functions that MLIR would only build from others,
   which loses all digits for small numbers.  */
LogicalResult uselibrary(ModuleOp module)
{
    SmallVector<Operation *> all;
    module.walk([&](Operation *op) {
        bool exact = isa<math::ExpM1Op, math::Log1pOp>(op);

        if (op->getNumResults() == 1 && op->getResult(0).getType().isF80() &&
            (exact || isa<math::CbrtOp, math::AsinhOp, math::AcoshOp,
                          math::AtanhOp, math::ErfOp, math::ErfcOp>(op)))
            calllong(module, op);
        else if (exact)
            all.push_back(op);
    });

    RewritePatternSet set(module.getContext());
    populateMathToLibmConversionPatterns(set);

    return applyOpPatternsGreedily(all, std::move(set));
}

/* The stack of a work item is in an address space of its own.  */
void movestack(ModuleOp module)
{
    constexpr int space = 5;
    SmallVector<memref::AllocaOp> all;
    module.walk([&](memref::AllocaOp op) { all.push_back(op); });

    for (memref::AllocaOp op : all) {
        OpBuilder b(op);
        MemRefType type = op.getType();
        auto own = MemRefType::get(type.getShape(), type.getElementType(),
                                   type.getLayout(), b.getI64IntegerAttr(space));
        Value memory = memref::AllocaOp::create(b, op.getLoc(), own,
                                                op.getAlignmentAttr());
        op.replaceAllUsesWith(
            memref::MemorySpaceCastOp::create(b, op.getLoc(), type, memory)
                .getResult());
        op.erase();
    }
}

/* Convert MODULE to the dialect llvm.  */
LogicalResult tollvm(ModuleOp module, const Target &target)
{
    PassManager pm(module.getContext());
    pm.enableVerifier(yo_flag("YOPI_VERIFY"));

    if (target.isgpu)
        movestack(module);

    /* Some accelerators convert small floats.  */
    if (StringRef(target.cpu).starts_with("gfx9")) {
        ArithToAMDGPUConversionPassOptions small;
        ConvertAMDGPUToROCDLPassOptions chip;
        small.chipset = chip.chipset = target.cpu;
        pm.addPass(createArithToAMDGPUConversionPass(small));
        pm.addPass(createConvertAMDGPUToROCDLPass(chip));
    }

    arith::ArithExpandOpsPassOptions expand;
    expand.includeBf16 = true;
    pm.addPass(arith::createArithExpandOpsPass(expand));

    ConvertFuncToLLVMPassOptions options;
    options.useBarePtrCallConv = true;

    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(affine::createAffineExpandIndexOpsPass());
    pm.addPass(createLowerAffinePass());
    pm.addPass(createConvertVectorToLLVMPass());
    pm.addPass(createSCFToControlFlowPass());
    pm.addPass(memref::createExpandStridedMetadataPass());
    pm.addPass(createLowerAffinePass());
    pm.addPass(createConvertMathToLLVMPass());
    if (!target.isgpu)
        pm.addPass(createConvertMathToLibmPass());

    /* Conversions of atomic operations need those of the branches.  */
    ConvertToLLVMPassOptions rest;
    rest.filterDialects = {"arith", "cf", "memref", "ub"};
    pm.addPass(createConvertToLLVMPass(rest));
    pm.addPass(createConvertFuncToLLVMPass(options));
    pm.addPass(createReconcileUnrealizedCastsPass());

    return pm.run(module);
}

/* Start the parts of LLVM for TARGET, and return a machine for it.  */
std::unique_ptr<llvm::TargetMachine> newmachine(const Target &target)
{
    if (target.isgpu) {
        LLVMInitializeAMDGPUTargetInfo();
        LLVMInitializeAMDGPUTarget();
        LLVMInitializeAMDGPUTargetMC();
        LLVMInitializeAMDGPUAsmPrinter();
    } else {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        llvm::InitializeNativeTargetAsmParser();
    }

    std::string error;
    llvm::Triple triple(target.triple);
    const auto *found = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!found) {
        yo_fail("%s", error.c_str());
        return nullptr;
    }

    llvm::TargetOptions options;
    options.AllowFPOpFusion = llvm::FPOpFusion::Fast;

    std::unique_ptr<llvm::TargetMachine> machine(found->createTargetMachine(
        triple, target.cpu, target.features, options, llvm::Reloc::PIC_,
        std::nullopt, llvm::CodeGenOptLevel::Aggressive));
    if (!machine)
        yo_fail("LLVM has no compiler for %s", target.cpu.c_str());

    return machine;
}

/* Optimize MODULE for TARGET and its MACHINE.  */
void optimize(llvm::Module &module, llvm::TargetMachine &machine,
              const Target &target)
{
    llvm::PipelineTuningOptions tuning;
    tuning.LoopVectorization = !target.isgpu;
    tuning.SLPVectorization = true;
    tuning.LoopInterleaving = true;

    llvm::PassBuilder builder(&machine, tuning);
    llvm::LoopAnalysisManager loops;
    llvm::FunctionAnalysisManager functions;
    llvm::CGSCCAnalysisManager calls;
    llvm::ModuleAnalysisManager modules;

    /* Vectors of functions like exp are in the C library.  */
    if (target.vectormath) {
        llvm::TargetLibraryInfoImpl library(module.getTargetTriple(),
                                            llvm::VectorLibrary::LIBMVEC);
        functions.registerPass(
            [&] { return llvm::TargetLibraryAnalysis(library); });
    }

    builder.registerModuleAnalyses(modules);
    builder.registerCGSCCAnalyses(calls);
    builder.registerFunctionAnalyses(functions);
    builder.registerLoopAnalyses(loops);
    builder.crossRegisterProxies(loops, functions, calls, modules);

    builder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3)
        .run(module, modules);
}

/* Set the properties that all functions of MODULE have.  */
void addattributes(llvm::Module &module, const Target &target)
{
    for (llvm::Function &f : module) {
        if (f.isDeclaration())
            continue;
        f.addFnAttr("target-cpu", target.cpu);
        f.addFnAttr("target-features", target.features);
        f.addFnAttr("denormal-fp-math", "ieee,ieee");
        f.addFnAttr(llvm::Attribute::NoUnwind);
        if (!target.isgpu)
            f.addFnAttr("prefer-vector-width",
                        std::to_string(target.vectorbits));
    }
}

/* Write MODULE to BYTES as a file of the kind TYPE.  */
int write(llvm::Module &module, llvm::TargetMachine &machine,
          llvm::CodeGenFileType type, llvm::SmallVectorImpl<char> &bytes)
{
    llvm::raw_svector_ostream stream(bytes);
    llvm::legacy::PassManager passes;

    if (machine.addPassesToEmitFile(passes, stream, nullptr, type))
        return yo_fail("LLVM cannot write an object file for this device");
    passes.run(module);

    return 0;
}

} // namespace

int emit(ModuleOp module, const Target &target, Program &p)
{
    llvm::StringMap<int64_t> units;
    for (auto func : module.getOps<func::FuncOp>()) {
        units[func.getName()] =
            func->getAttrOfType<IntegerAttr>(mark::units).getInt();
        addhints(func);
        for (StringRef name : {mark::step, mark::units, mark::work})
            func->removeAttr(name);
    }

    if ((!target.isgpu && failed(uselibrary(module))) ||
        failed(tollvm(module, target)))
        return -1;
    dump(module, "llvm");

    auto machine = newmachine(target);
    if (!machine)
        return -1;

    llvm::LLVMContext context;
    auto code = translateModuleToLLVMIR(module, context);
    if (!code)
        return yo_fail("internal: MLIR cannot translate a step to LLVM");
    code->setTargetTriple(llvm::Triple(target.triple));
    code->setDataLayout(machine->createDataLayout());

    for (const std::string &name : p.names) {
        llvm::Function *body = code->getFunction(name);
        body->setName(name + ".body");
        body->setLinkage(llvm::Function::InternalLinkage);
        if (target.isgpu)
            wrapgpu(*body, name, units[name]);
        else
            wrapcpu(*body, name);
    }
    addattributes(*code, target);

    if (llvm::verifyModule(*code, &llvm::errs()))
        return yo_fail("internal: a step is not valid for LLVM");

    optimize(*code, *machine, target);
    if (wantsdump("ir"))
        code->print(llvm::errs(), nullptr);
    if (wantsdump("asm")) {
        llvm::SmallVector<char, 0> text;
        auto copy = llvm::CloneModule(*code);
        if (!write(*copy, *machine, llvm::CodeGenFileType::AssemblyFile, text))
            llvm::errs() << StringRef(text.data(), text.size());
    }

    llvm::SmallVector<char, 0> bytes;
    if (write(*code, *machine, llvm::CodeGenFileType::ObjectFile, bytes))
        return -1;
    p.object.assign(bytes.begin(), bytes.end());

    return 0;
}

} // namespace yo
