/* emit.cc - From steps to machine code.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each step has a body, and a function around it that the device calls.  */

#include "ir/ir.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/Cloning.h"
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
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Tell LLVM what is known about the pointers of FUNC.  */
void
add_hints (func::FuncOp func)
{
    Builder b (func.getContext ());
    unsigned out = 0;

    for (BlockArgument arg : func.getArguments ())
    {
        unsigned i = arg.getArgNumber ();

        func.setArgAttr (i, "llvm.noundef", b.getUnitAttr ());
        auto ty = dyn_cast<MemRefType> (arg.getType ());

        if (!ty)
            continue;

        int64_t bytes = ty.getNumElements () * ty.getElementTypeBitWidth () / 8;

        for (const char *name :
             { "llvm.noalias", "llvm.nonnull", "llvm.readonly" })
            func.setArgAttr (i, name, b.getUnitAttr ());

        func.setArgAttr (i, "llvm.align", b.getI64IntegerAttr (64));
        func.setArgAttr (i, "llvm.dereferenceable",
                         b.getI64IntegerAttr (bytes));

        out = i;
    }

    /* The last pointer has the results.  */
    func.removeArgAttr (out, "llvm.readonly");
}

/* Replace OP on a long double by a call of the C library, whose name is
   the one of the operation with an L.  */
void
call_long_double (ModuleOp mod, Operation *op)
{
    std::string name = (op->getName ().stripDialect () + "l").str ();
    OpBuilder b = OpBuilder::atBlockEnd (mod.getBody ());

    if (!mod.lookupSymbol (name))
        func::FuncOp::create (
            b, op->getLoc (), name,
            b.getFunctionType (op->getOperandTypes (), op->getResultTypes ()))
            .setPrivate ();

    b.setInsertionPoint (op);
    op->replaceAllUsesWith (func::CallOp::create (
        b, op->getLoc (), name, op->getResultTypes (), op->getOperands ()));

    op->erase ();
}

/* Let the C library compute functions that MLIR would only build from
   others, which loses all digits for small numbers.  */
LogicalResult
use_library (ModuleOp mod)
{
    SmallVector<Operation *> all;

    mod.walk (
        [&] (Operation *op)
        {
            bool exact = isa<math::ExpM1Op, math::Log1pOp> (op);

            if (op->getNumResults () == 1
                && op->getResult (0).getType ().isF80 ()
                && (exact
                    || isa<math::CbrtOp, math::AsinhOp, math::AcoshOp,
                           math::AtanhOp, math::ErfOp, math::ErfcOp> (op)))
                call_long_double (mod, op);
            else if (exact)
                all.push_back (op);
        });

    RewritePatternSet set (mod.getContext ());
    populateMathToLibmConversionPatterns (set);

    return applyOpPatternsGreedily (all, std::move (set));
}

/* The stack of a work item is in an address space of its own, and memory
   of a group is a global.  */
void
move_stack (ModuleOp mod)
{
    constexpr int space = 5;
    unsigned num_globals = 0;

    for (auto op : collect<memref::AllocaOp> (mod))
    {
        OpBuilder b (op);
        MemRefType ty = op.getType ();

        if (ty.getMemorySpaceAsInt () == group_space)
        {
            std::string name = "group" + std::to_string (num_globals++);
            auto top = OpBuilder::atBlockBegin (
                op->getParentOfType<ModuleOp> ().getBody ());

            memref::GlobalOp::create (
                top, op.getLoc (), name, b.getStringAttr ("private"), ty,
                b.getUnitAttr (),
                /*constant=*/false, /*alignment=*/IntegerAttr ());
            op.replaceAllUsesWith (
                memref::GetGlobalOp::create (b, op.getLoc (), ty, name)
                    .getResult ());

            op.erase ();
            continue;
        }

        auto own
            = MemRefType::get (ty.getShape (), ty.getElementType (),
                               ty.getLayout (), b.getI64IntegerAttr (space));

        Value memory = memref::AllocaOp::create (b, op.getLoc (), own,
                                                 op.getAlignmentAttr ());

        op.replaceAllUsesWith (
            memref::MemorySpaceCastOp::create (b, op.getLoc (), ty, memory)
                .getResult ());

        op.erase ();
    }
}

/* Let LLVM see the larger and the smaller of two numbers as one operation.
   It only makes vectors of reductions that it knows.  */
void
keep_extremes (ModuleOp mod)
{
    mod.walk (
        [] (Operation *op)
        {
            Type ty
                = op->getNumResults () ? op->getResult (0).getType () : Type ();

            if (!isa<arith::MaximumFOp, arith::MinimumFOp> (op)
                || !(getElementTypeOrSelf (ty).isF32 ()
                     || getElementTypeOrSelf (ty).isF64 ()))
                return;

            /* Vectors with several dimensions are cut later.  */
            if (auto vector = dyn_cast<VectorType> (ty);
                vector && vector.getRank () != 1)
                return;

            OpBuilder b (op);
            LLVM::FastmathFlags flags = arith::convertArithFastMathFlagsToLLVM (
                cast<arith::ArithFastMathInterface> (op)
                    .getFastMathFlagsAttr ()
                    .getValue ());

            Value x = op->getOperand (0), y = op->getOperand (1), out;

            if (isa<arith::MaximumFOp> (op))
                out = LLVM::MaximumOp::create (b, op->getLoc (), ty, x, y,
                                               flags);
            else
                out = LLVM::MinimumOp::create (b, op->getLoc (), ty, x, y,
                                               flags);

            op->getResult (0).replaceAllUsesWith (out);
            op->erase ();
        });
}

/* Convert the modules in MOD to the dialect llvm.  */
LogicalResult
lower_to_llvm (ModuleOp mod, const yo_target_t &target)
{
    PassManager all (mod.getContext ());
    all.enableVerifier (yo_flag ("YO_VERIFY"));
    OpPassManager &pm = all.nest<ModuleOp> ();

    if (target.isgpu)
        move_stack (mod);
    else
        keep_extremes (mod);

    /* Some accelerators convert small floats.  */
    if (StringRef (target.cpu).starts_with ("gfx9"))
    {
        ArithToAMDGPUConversionPassOptions small;
        ConvertAMDGPUToROCDLPassOptions chip;

        small.chipset = chip.chipset = target.cpu;
        pm.addPass (createArithToAMDGPUConversionPass (small));
        pm.addPass (createConvertAMDGPUToROCDLPass (chip));
    }

    arith::ArithExpandOpsPassOptions expand;

    expand.includeBf16 = true;
    pm.addPass (arith::createArithExpandOpsPass (expand));

    ConvertFuncToLLVMPassOptions options;

    options.useBarePtrCallConv = true;

    pm.addPass (createCanonicalizerPass ());
    pm.addPass (createCSEPass ());
    pm.addPass (affine::createAffineExpandIndexOpsPass ());
    pm.addPass (createLowerAffinePass ());
    pm.addPass (createConvertVectorToLLVMPass ());
    pm.addPass (createSCFToControlFlowPass ());
    pm.addPass (memref::createExpandStridedMetadataPass ());
    pm.addPass (createLowerAffinePass ());
    pm.addPass (createConvertMathToLLVMPass ());

    if (!target.isgpu)
        pm.addPass (createConvertMathToLibmPass ());

    /* Conversions of atomic operations need those of the branches.  */
    ConvertToLLVMPassOptions rest;

    rest.filterDialects = { "arith", "cf", "memref", "ub" };
    pm.addPass (createConvertToLLVMPass (rest));
    pm.addPass (createConvertFuncToLLVMPass (options));
    pm.addPass (createReconcileUnrealizedCastsPass ());

    return all.run (mod);
}

/* Start the parts of LLVM for TARGET.  Only one thread may do that.  */
void
start_llvm (const yo_target_t &target)
{
    if (target.isgpu)
    {
        LLVMInitializeAMDGPUTargetInfo ();
        LLVMInitializeAMDGPUTarget ();
        LLVMInitializeAMDGPUTargetMC ();
        LLVMInitializeAMDGPUAsmPrinter ();
    }
    else
    {
        llvm::InitializeNativeTarget ();
        llvm::InitializeNativeTargetAsmPrinter ();
        llvm::InitializeNativeTargetAsmParser ();
    }
}

/* Return a machine for TARGET, or null on errors.  */
std::unique_ptr<llvm::TargetMachine>
create_target_machine (const yo_target_t &target)
{
    std::string error;

    llvm::Triple triple (target.triple);
    const auto *found = llvm::TargetRegistry::lookupTarget (triple, error);

    if (!found)
        return yo_fail ("%s", error.c_str ()), nullptr;

    llvm::TargetOptions options;

    options.AllowFPOpFusion = llvm::FPOpFusion::Fast;

    std::unique_ptr<llvm::TargetMachine> machine (found->createTargetMachine (
        triple, target.cpu, target.features, options, llvm::Reloc::PIC_,
        std::nullopt, llvm::CodeGenOptLevel::Aggressive));

    if (!machine)
        yo_fail ("LLVM has no compiler for %s", target.cpu);

    return machine;
}

/* Return whether LOOP is short, adds floats and calls nothing.  */
bool
is_plain_sum (const llvm::Loop &loop)
{
    constexpr unsigned most_ops = 16;
    bool has_sum = false;
    unsigned ops = 0;

    for (llvm::BasicBlock *block : loop.blocks ())
    {
        for (llvm::Instruction &x : *block)
        {
            if (isa<llvm::CallInst> (x))
                return false;

            if (!isa<llvm::FPMathOperator> (x))
                continue;

            /* Only reductions may change their order.  */
            has_sum |= x.getOpcode () == llvm::Instruction::FAdd
                       && x.hasAllowReassoc ();

            ++ops;
        }
    }

    return has_sum && ops <= most_ops;
}

/* Tell LLVM what it cannot know about the loops of MOD.  */
void
advise_loops (llvm::Module &mod)
{
    constexpr unsigned sums = 8, long_sum = 256, large = 32, brief = 16;

    llvm::TargetLibraryInfoImpl library (mod.getTargetTriple ());

    for (llvm::Function &f : mod)
    {
        if (f.isDeclaration ())
            continue;

        llvm::DominatorTree tree (f);
        llvm::LoopInfo loops (tree);
        llvm::AssumptionCache cache (f);
        llvm::TargetLibraryInfo info (library, &f);
        llvm::ScalarEvolution trips (f, info, cache, tree, loops);

        for (llvm::Loop *loop : loops.getLoopsInPreorder ())
        {
            unsigned count = trips.getSmallConstantTripCount (loop);

            /* An addition takes up to four cycles, and two begin in each, but
               LLVM only makes four sums at once.  */
            if (loop->isInnermost () && count >= long_sum
                && is_plain_sum (*loop))
                loop->addIntLoopAttribute ("llvm.loop.interleave.count", sums);

            /* What is left over of blocks is too short for vectors, and there
               are many such loops if lengths are dynamic.  */
            unsigned most = trips.getSmallConstantMaxTripCount (loop);

            if (!count && most && most <= brief)
            {
                loop->addIntLoopAttribute ("llvm.loop.vectorize.width", 1);
                loop->addIntLoopAttribute ("llvm.loop.interleave.count", 1);
                loop->addStringLoopAttribute ("llvm.loop.unroll.disable");
            }

            /* Copies of a loop around a long one only make the code longer.
               Those with a dynamic length are distributed, and long.  */
            llvm::Loop *outer = loop->getParentLoop ();

            if ((!count || count >= large) && outer)
                outer->addStringLoopAttribute ("llvm.loop.unroll.disable");
        }
    }
}

/* Optimize MOD for TARGET and its MACHINE.  */
void
optimize (llvm::Module &mod, llvm::TargetMachine &machine,
          const yo_target_t &target)
{
    llvm::PipelineTuningOptions tuning;

    tuning.LoopVectorization = !target.isgpu;
    tuning.SLPVectorization = true;
    tuning.LoopInterleaving = true;

    llvm::PassBuilder the_builder (&machine, tuning);
    llvm::LoopAnalysisManager loops;
    llvm::FunctionAnalysisManager functions;
    llvm::CGSCCAnalysisManager calls;
    llvm::ModuleAnalysisManager modules;

    /* Vectors of functions like exp are in the C library.  */
    if (target.vectormath)
    {
        llvm::TargetLibraryInfoImpl library (mod.getTargetTriple (),
                                             llvm::VectorLibrary::LIBMVEC);

        functions.registerPass (
            [&] { return llvm::TargetLibraryAnalysis (library); });
    }

    the_builder.registerModuleAnalyses (modules);
    the_builder.registerCGSCCAnalyses (calls);
    the_builder.registerFunctionAnalyses (functions);
    the_builder.registerLoopAnalyses (loops);
    the_builder.crossRegisterProxies (loops, functions, calls, modules);

    the_builder.buildPerModuleDefaultPipeline (llvm::OptimizationLevel::O3)
        .run (mod, modules);
}

/* Set the properties that all functions of MOD have.  */
void
add_attributes (llvm::Module &mod, const yo_target_t &target)
{
    for (llvm::Function &f : mod)
    {
        if (f.isDeclaration ())
            continue;

        f.addFnAttr ("target-cpu", target.cpu);
        f.addFnAttr ("target-features", target.features);
        f.addFnAttr ("denormal-fp-math", "ieee,ieee");
        f.addFnAttr (llvm::Attribute::NoUnwind);

        if (!target.isgpu)
            f.addFnAttr ("prefer-vector-width",
                         std::to_string (target.vectorbits));

        /* MLIR exchanges lanes with a line of assembler, which has no memory.
         */
        for (llvm::Instruction &x : llvm::instructions (f))
        {
            auto *call = dyn_cast<llvm::CallInst> (&x);

            if (call && call->isInlineAsm ())
                call->setDoesNotAccessMemory ();
        }
    }
}

/* Write MOD to BYTES as a file of the kind TY.  */
LogicalResult
write (llvm::Module &mod, llvm::TargetMachine &machine,
       llvm::CodeGenFileType ty, llvm::SmallVectorImpl<char> &bytes)
{
    llvm::raw_svector_ostream stream (bytes);
    llvm::legacy::PassManager passes;

    if (machine.addPassesToEmitFile (passes, stream, nullptr, ty))
        return yo_fail ("LLVM cannot write an object file for this device"),
               failure ();

    passes.run (mod);

    return success ();
}

/* A step on its way from MLIR to an object file.  No two of them share
   anything of LLVM, so that threads can compile them at the same time.  */
struct step_compiler
{
    const yo_target_t &target;
    std::string name;
    SmallVectorImpl<char> &object;
    std::unique_ptr<llvm::TargetMachine> machine;
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> code;
    std::string error;

    step_compiler (const yo_target_t &target, size_t number,
                   SmallVectorImpl<char> &object)
        : target (target), name ("step" + std::to_string (number)),
          object (object)
    {
    }

    LogicalResult translate (ModuleOp mod, StringRef symbol, int64_t units);
    LogicalResult compile ();
};

/* Translate MOD, which has the step in the dialect llvm.  */
LogicalResult
step_compiler::translate (ModuleOp mod, StringRef symbol, int64_t units)
{
    machine = create_target_machine (target);

    if (!machine)
        return failure ();

    code = translateModuleToLLVMIR (mod, context);

    if (!code)
        return yo_fail ("internal: MLIR cannot translate a step to LLVM"),
               failure ();

    code->setTargetTriple (llvm::Triple (target.triple));
    code->setDataLayout (machine->createDataLayout ());

    llvm::Function *body = code->getFunction (symbol);

    body->setName (name + ".body");
    body->setLinkage (llvm::Function::InternalLinkage);

    if (target.isgpu)
        wrap_for_gpu (*body, name, units);
    else
        wrap_for_cpu (*body, name);

    add_attributes (*code, target);

    if (llvm::Triple (target.triple).isX86 ())
        add_far_copy (*body, mod.lookupSymbol<LLVM::LLVMFuncOp> (symbol),
                      target);

    return success ();
}

/* Optimize the step, and write its object file.  */
LogicalResult
step_compiler::compile ()
{
    if (!target.isgpu)
        advise_loops (*code);

    if (llvm::verifyModule (*code, &llvm::errs ()))
        return yo_fail ("internal: a step is not valid for LLVM"), failure ();

    optimize (*code, *machine, target);

    if (llvm::Triple (target.triple).isX86 ())
        write_past_caches (*code, target);

    if (should_dump ("ir"))
        code->print (llvm::errs (), nullptr);

    if (should_dump ("asm"))
    {
        llvm::SmallVector<char, 0> text;
        auto copy = llvm::CloneModule (*code);

        if (succeeded (write (*copy, *machine,
                              llvm::CodeGenFileType::AssemblyFile, text)))
            llvm::errs () << StringRef (text.data (), text.size ());
    }

    return write (*code, *machine, llvm::CodeGenFileType::ObjectFile, object);
}

/* Compile the steps FIRST to LAST of the only slot.  */
void
compile_steps (void *const *slots, const int64_t *, int64_t first, int64_t last)
{
    auto *steps = static_cast<std::unique_ptr<step_compiler> *> (slots[0]);

    for (int64_t i = first; i < last; ++i)
    {
        /* Each thread has a last error of its own.  */
        if (failed (steps[i]->compile ()))
            steps[i]->error = yo_error ();
    }
}

}

LogicalResult
emit_objects (ModuleOp mod, const yo_target_t &target, draft &d)
{
    /* Each step gets a module of its own, and the passes run on all of them
       at the same time.  */
    llvm::StringMap<std::pair<ModuleOp, int64_t>> parts;

    for (auto func : llvm::to_vector (mod.getOps<func::FuncOp> ()))
    {
        int64_t units
            = func->getAttrOfType<IntegerAttr> (mark::units).getInt ();

        if (func->hasAttr (mark::unit_terms))
            units = 0;

        add_hints (func);

        for (StringRef name :
             { mark::step, mark::units, mark::work, mark::work_terms,
               mark::unit_terms, mark::most_units, mark::batch })
            func->removeAttr (name);

        auto part = ModuleOp::create (func.getLoc ());

        mod.push_back (part);
        func->remove ();
        part.push_back (func);

        if (!target.isgpu && failed (use_library (part)))
            return failure ();

        parts[func.getName ()] = { part, units };
    }

    if (failed (lower_to_llvm (mod, target)))
        return failure ();

    dump (mod, "llvm");

    start_llvm (target);
    d.objects.resize (d.steps.size ());
    std::vector<std::unique_ptr<step_compiler>> steps;

    for (auto [i, symbol] : llvm::enumerate (d.steps))
    {
        auto [part, units] = parts.at (symbol);
        steps.push_back (
            std::make_unique<step_compiler> (target, i, d.objects[i]));

        if (failed (steps.back ()->translate (part, symbol, units)))
            return failure ();
    }

    void *slot = steps.data ();
    int64_t count = int64_t (steps.size ());

    if (should_dump ("ir") || should_dump ("asm"))
        compile_steps (&slot, nullptr, 0, count);
    else
        yo_parallel (compile_steps, &slot, nullptr, count, count * 5'000'000,
                     target.isgpu ? yo_numcores () : target.cores);

    for (const auto &step : steps)
    {
        if (!step->error.empty ())
            return yo_fail ("%s", step->error.c_str ()), failure ();
    }

    return success ();
}

}
