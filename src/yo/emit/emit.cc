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
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/Scalar/InferAlignment.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/num.h"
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

/* Convert numbers with more than 32 bits to BF16 through F32.  Older versions
   of GCC come without the functions that LLVM would call.  If digits are lost
   on the way, the last bit is set, so that the second conversion rounds like a
   single one.  */
LogicalResult
narrow_to_bf16 (arith::TruncFOp op, PatternRewriter &b)
{
    num_t x (b, op.getIn ());
    Type wide = getElementTypeOrSelf (x.v);

    if (!getElementTypeOrSelf (op.getType ()).isBF16 ()
        || wide.getIntOrFloatBitWidth () <= 32)
        return failure ();

    num_t y = convert<arith::TruncFOp> (x, b.getF32Type ());
    num_t back = convert<arith::ExtFOp> (y, wide);
    num_t bits = convert<arith::BitcastOp> (y, b.getI32Type ());
    num_t size (b, math::AbsFOp::create (b, op.getLoc (), x));
    num_t near (b, math::AbsFOp::create (b, op.getLoc (), back));

    bits = select (near > size, bits - 1, bits);
    bits = select (back != x, bits | 1, bits);

    y = convert<arith::BitcastOp> (bits, b.getF32Type ());
    b.replaceOp (op, Value (convert<arith::TruncFOp> (y, b.getBF16Type ())));

    return success ();
}

/* Let OP compute with F32 instead of BF16, and add the conversions to FRESH.
   Processors can only convert BF16, and LLVM would call a function for each
   number.  */
void
widen_bf16 (Operation *op, SmallVectorImpl<Operation *> &fresh)
{
    OpBuilder b (op);
    auto widen = [&] (Value v) -> Type
    {
        auto shaped = dyn_cast<ShapedType> (v.getType ());

        if (!getElementTypeOrSelf (v).isBF16 ())
            return {};

        return shaped ? shaped.clone (b.getF32Type ()) : Type (b.getF32Type ());
    };

    for (OpOperand &x : op->getOpOperands ())
        if (Type wide = widen (x.get ()))
        {
            auto more
                = arith::ExtFOp::create (b, op->getLoc (), wide, x.get ());

            x.set (more);
            fresh.push_back (more);
        }

    b.setInsertionPointAfter (op);

    for (Value v : op->getResults ())
        if (Type wide = widen (v))
        {
            Type narrow = v.getType ();

            v.setType (wide);
            auto less = arith::TruncFOp::create (b, op->getLoc (), narrow, v);

            v.replaceAllUsesExcept (less, less);
            fresh.push_back (less);
        }
}

/* Return whether OP computes with floats, and does not only move their
   bits.  */
bool
is_calculation (Operation *op)
{
    return isa<arith::ArithDialect, math::MathDialect, vector::VectorDialect> (
               op->getDialect ())
           && (op->hasTrait<OpTrait::Elementwise> ()
               || isa<vector::ReductionOp> (op))
           && !isa<arith::ExtFOp, arith::TruncFOp, arith::BitcastOp,
                   arith::SelectOp, arith::NegFOp, math::AbsFOp,
                   math::CopySignOp> (op);
}

/* Expand what LLVM does not know, or what MLIR would build from other
   functions, which loses all digits for small numbers.  Processors call the C
   library for these.  */
LogicalResult
expand_math (ModuleOp mod, bool isgpu)
{
    SmallVector<Operation *> all;

    mod.walk (
        [&] (Operation *op)
        {
            if (!isgpu && is_calculation (op))
                widen_bf16 (op, all);

            bool isfn
                = isa<math::ExpM1Op, math::Log1pOp, math::CbrtOp, math::AsinhOp,
                      math::AcoshOp, math::AtanhOp, math::ErfOp, math::ErfcOp> (
                    op);

            /* For processors, LLVM is slow for these with other floats.  */
            bool isextreme
                = !isgpu && isa<arith::MaximumFOp, arith::MinimumFOp> (op)
                  && !getElementTypeOrSelf (op->getResult (0)).isF32 ()
                  && !getElementTypeOrSelf (op->getResult (0)).isF64 ();

            if (isfn && op->getResult (0).getType ().isF80 ())
                call_long_double (mod, op);
            else if (isfn || isextreme
                     || isa<arith::ExtFOp, arith::TruncFOp> (op))
                all.push_back (op);
        });

    RewritePatternSet set (mod.getContext ());

    arith::populateArithExpandOpsPatterns (set);
    arith::populateExpandBFloat16Patterns (set);

    if (!isgpu)
    {
        set.add (narrow_to_bf16);
        populateMathToLibmConversionPatterns (set);
    }

    return applyOpPatternsGreedily (all, std::move (set));
}

/* Give memory of a group a global, and let the stack of a work item be in the
   address space that the GPU has for it.  */
void
move_stack (ModuleOp mod, const yo_target_t &target)
{
    constexpr int64_t stack_space = 5;

    for (auto op : collect<memref::AllocaOp> (mod))
    {
        OpBuilder b (op);
        Location loc = op.getLoc ();
        MemRefType ty = op.getType ();
        Value memory;

        if (ty.getMemorySpaceAsInt () == group_space)
        {
            auto part = op->getParentOfType<ModuleOp> ();

            OpBuilder top (part.getBodyRegion ());

            auto shared = memref::GlobalOp::create (
                top, loc, "group", b.getStringAttr ("private"), ty,
                b.getUnitAttr (), /*constant=*/false,
                /*alignment=*/IntegerAttr ());

            SymbolTable (part).insert (shared);
            memory = memref::GetGlobalOp::create (b, loc, ty,
                                                  shared.getSymName ());
        }
        else if (is_nvidia (target))
        {
            /* LLVM moves this itself.  */
            continue;
        }
        else
        {
            MemRefType own = MemRefType::Builder (ty).setMemorySpace (
                b.getI64IntegerAttr (stack_space));

            memory = memref::AllocaOp::create (b, loc, own,
                                               op.getAlignmentAttr ());

            memory = memref::MemorySpaceCastOp::create (b, loc, ty, memory);
        }

        op.replaceAllUsesWith (memory);
        op.erase ();
    }
}

/* Convert the modules in MOD to the dialect llvm.  */
LogicalResult
lower_to_llvm (ModuleOp mod, const yo_target_t &target)
{
    PassManager all (mod.getContext ());
    all.enableVerifier (yo_flag ("YO_VERIFY"));
    OpPassManager &pm = all.nest<ModuleOp> ();

    if (target.isgpu)
        move_stack (mod, target);

    /* Some accelerators convert small floats.  */
    if (StringRef (target.cpu).starts_with ("gfx9"))
    {
        ArithToAMDGPUConversionPassOptions small;
        ConvertAMDGPUToROCDLPassOptions chip;

        small.chipset = chip.chipset = target.cpu;
        pm.addPass (createArithToAMDGPUConversionPass (small));
        pm.addPass (createConvertAMDGPUToROCDLPass (chip));
    }

    ConvertFuncToLLVMPassOptions options;

    options.useBarePtrCallConv = true;

    pm.addPass (affine::createAffineExpandIndexOpsPass ());
    pm.addPass (createLowerAffinePass ());
    pm.addPass (createConvertVectorToLLVMPass ());
    pm.addPass (createSCFToControlFlowPass ());
    pm.addPass (memref::createExpandStridedMetadataPass ());
    pm.addPass (createLowerAffinePass ());
    pm.addPass (createConvertMathToLLVMPass ());

    /* Conversions of atomic operations need those of the branches.  */
    ConvertToLLVMPassOptions rest;

    rest.filterDialects = { "arith", "cf", "memref", "ub" };
    pm.addPass (createConvertToLLVMPass (rest));
    pm.addPass (createConvertFuncToLLVMPass (options));
    pm.addPass (createReconcileUnrealizedCastsPass ());

    return all.run (mod);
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

            ops++;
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

    llvm::PassBuilder builder (&machine, tuning);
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

    /* LLVM only reads several numbers at once if it knows that their place is
       aligned, which it does not see through a cast of the pointer.  */
    if (is_nvidia (target))
        builder.registerOptimizerLastEPCallback (
            [] (llvm::ModulePassManager &passes, auto...)
            {
                llvm::FunctionPassManager last;

                last.addPass (llvm::InferAddressSpacesPass ());
                last.addPass (llvm::InferAlignmentPass ());
                passes.addPass (
                    llvm::createModuleToFunctionPassAdaptor (std::move (last)));
            });

    builder.registerModuleAnalyses (modules);
    builder.registerCGSCCAnalyses (calls);
    builder.registerFunctionAnalyses (functions);
    builder.registerLoopAnalyses (loops);
    builder.crossRegisterProxies (loops, functions, calls, modules);

    builder.buildPerModuleDefaultPipeline (llvm::OptimizationLevel::O3)
        .run (mod, modules);
}

/* Let the atomic operation X, of a GPU, only be one for the GPU itself.  Yo has
   updates of single numbers, and nobody looks at others because of them.  */
void
relax_update (llvm::Instruction &x, const yo_target_t &target)
{
    constexpr auto order = llvm::AtomicOrdering::Monotonic;
    auto scope = x.getContext ().getOrInsertSyncScopeID (
        is_nvidia (target) ? "device" : "agent");

    if (auto *update = dyn_cast<llvm::AtomicRMWInst> (&x))
    {
        update->setOrdering (order);
        update->setSyncScopeID (scope);
    }
    else if (auto *swap = dyn_cast<llvm::AtomicCmpXchgInst> (&x))
    {
        swap->setSuccessOrdering (order);
        swap->setFailureOrdering (order);
        swap->setSyncScopeID (scope);
    }
}

/* Set the properties that all functions of MOD have.  */
void
add_attributes (llvm::Module &mod, const yo_target_t &target)
{
    for (llvm::Function &f : mod)
    {
        if (f.isDeclaration ())
            continue;

        f.addFnAttr (llvm::Attribute::NoUnwind);

        if (!target.isgpu)
            f.addFnAttr ("prefer-vector-width",
                         std::to_string (target.vectorbits));

        /* MLIR exchanges lanes with a line of assembler, which has no memory.
         */
        for (llvm::Instruction &x : llvm::instructions (f))
        {
            if (target.isgpu)
                relax_update (x, target);

            auto *call = dyn_cast<llvm::CallInst> (&x);

            if (call && call->isInlineAsm ())
                call->setDoesNotAccessMemory ();
        }
    }
}

/* Write MOD to BYTES as a file of the kind TY.  */
LogicalResult
write (llvm::Module &mod, llvm::TargetMachine &machine,
       llvm::CodeGenFileType ty, SmallVectorImpl<char> &bytes)
{
    llvm::raw_svector_ostream stream (bytes);
    llvm::legacy::PassManager passes;

    if (machine.addPassesToEmitFile (passes, stream, nullptr, ty))
        return yo_fail ("LLVM cannot write an object file for this device"),
               failure ();

    passes.run (mod);

    return success ();
}

/* Compile the step with PHASES, whose functions are in PART, to OBJECT, a file
   of the kind TY, where it is called NAME.  */
LogicalResult
compile_step (ModuleOp part, ArrayRef<phase_t> phases, const std::string &name,
              const yo_target_t &target, llvm::CodeGenFileType ty,
              SmallVectorImpl<char> &object)
{
    auto machine = create_target_machine (target);

    if (!machine)
        return failure ();

    llvm::LLVMContext context;
    auto mod = translateModuleToLLVMIR (part, context);

    if (!mod)
        return yo_fail ("internal: MLIR cannot translate a step to LLVM"),
               failure ();

    mod->setTargetTriple (machine->getTargetTriple ());
    mod->setDataLayout (machine->createDataLayout ());

    SmallVector<row_phase_t> bodies;

    for (const phase_t &phase : phases)
    {
        llvm::Function *body = mod->getFunction (phase.name);

        body->setLinkage (llvm::Function::InternalLinkage);
        bodies.push_back (
            { body, phase.args,
              get_number (part.lookupSymbol (phase.name), mark::row_units) });
    }

    llvm::Function *body = bodies[0].body;
    Operation *func = part.lookupSymbol (phases[0].name);

    if (phases.size () > 1)
    {
        join_for_gpu (bodies, target, name);
    }
    else if (target.isgpu)
    {
        bool isopen = func->hasAttr (mark::unit_terms);

        wrap_for_gpu (*body, target, name,
                      isopen ? 0 : get_number (func, mark::units));
    }
    else
    {
        wrap_for_cpu (*body, name);
    }

    add_attributes (*mod, target);

    if (!target.isgpu)
        advise_loops (*mod);

    bool isx86 = machine->getTargetTriple ().isX86 ();

    if (isx86)
        add_far_copy (*body, func, target);

    if (llvm::verifyModule (*mod, &llvm::errs ()))
        return yo_fail ("internal: a step is not valid for LLVM"), failure ();

    optimize (*mod, *machine, target);

    if (isx86)
        write_past_caches (*mod);

    if (should_dump ("ir"))
        mod->print (llvm::errs (), nullptr);

    if (should_dump ("asm"))
    {
        SmallVector<char, 0> text;
        auto copy = llvm::CloneModule (*mod);

        if (succeeded (write (*copy, *machine,
                              llvm::CodeGenFileType::AssemblyFile, text)))
            llvm::errs () << text;
    }

    return write (*mod, *machine, ty, object);
}

/* What the threads that compile share.  Each step has a module, an object
   file and an error of its own.  */
struct emit_job
{
    const yo_target_t &target;
    draft_t &d;
    SmallVector<ModuleOp> mods;
    SmallVector<std::string> errors;
};

typedef struct emit_job emit_job_t;

/* Compile the steps FIRST to LAST of the job in the only slot.  */
void
compile_steps (void *const *slots, const int64_t *, int64_t first, int64_t last)
{
    auto &job = *static_cast<emit_job_t *> (slots[0]);
    auto ty = job.d.istext || is_nvidia (job.target)
                  ? llvm::CodeGenFileType::AssemblyFile
                  : llvm::CodeGenFileType::ObjectFile;

    for (int64_t i = first; i < last; i++)
    {
        /* Each thread has a last error of its own.  */
        if (failed (compile_step (job.mods[i], job.d.steps[i],
                                  "step" + std::to_string (i), job.target, ty,
                                  job.d.objects[i])))
            job.errors[i] = yo_lasterr ();
    }
}

}

/* Compile the steps in MOD for TARGET to object files in D, on many threads.
   This fails with the error of the first step that has one.  */
LogicalResult
emit_objects (ModuleOp mod, const yo_target_t &target, draft_t &d)
{
    int64_t count = d.steps.size ();
    emit_job_t job = { target, d, {}, {} };
    void *slot = &job;

    d.objects.resize (count);
    job.errors.resize (count);

    /* Each step gets a module of its own, and the passes run on all of them
       at the same time.  */
    auto steps = llvm::to_vector (mod.getOps<func::FuncOp> ());

    for (func::FuncOp func : steps)
        add_hints (func);

    for (const phases_t &phases : d.steps)
    {
        auto part = ModuleOp::create (mod.getLoc ());

        for (const phase_t &phase : phases)
        {
            if (!part.lookupSymbol (phase.name))
                part.push_back (mod.lookupSymbol (phase.name)->clone ());
        }

        mod.push_back (part);
        job.mods.push_back (part);

        if (failed (expand_math (part, target.isgpu)))
            return failure ();
    }

    for (func::FuncOp func : steps)
        func.erase ();

    if (failed (lower_to_llvm (mod, target)))
        return failure ();

    dump (mod, "llvm");
    yo_startllvm ();

    /* What is printed must not mix.  */
    if (should_dump ("ir") || should_dump ("asm"))
        compile_steps (&slot, nullptr, 0, count);
    else
        yo_parallel (compile_steps, &slot, nullptr, count, count * 5'000'000,
                     target.isgpu ? yo_numcores () : target.cores);

    for (const std::string &error : job.errors)
    {
        if (!error.empty ())
            return yo_fail ("%s", error.c_str ()), failure ();
    }

    return success ();
}

}
